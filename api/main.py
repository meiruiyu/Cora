"""Cora REST API (FastAPI).

Run locally:  uvicorn api.main:app --port 8000
Interactive docs: http://localhost:8000/docs     Demo page: http://localhost:8000/
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cora import __version__
from cora.agent import CoraSession
from cora.llm import LLM, llm_from_env
from cora.policy import RULES, PolicyGuard
from cora.store import ALL_TOOLS, Store, ToolError, WRITE_TOOLS

STATIC = Path(__file__).parent / "static"
MAX_SESSIONS = 200

app = FastAPI(
    title="Cora API",
    version=__version__,
    description="An AI customer service agent that manages online orders while following store policy. "
                "Every action the model proposes is checked by a policy guard and logged.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_llm: LLM | None = None
_llm_lock = threading.Lock()
_sessions: dict[str, CoraSession] = {}


def get_llm() -> LLM:
    global _llm
    with _llm_lock:
        if _llm is None:
            _llm = llm_from_env()
        return _llm


def set_llm(llm: LLM) -> None:
    """Used by tests to plug in a scripted model."""
    global _llm
    _llm = llm


def get_session(session_id: str) -> CoraSession:
    s = _sessions.get(session_id)
    if s is None:
        raise HTTPException(404, f"Unknown session '{session_id}'. Create one with POST /sessions or /chat.")
    return s


def new_session(guard: bool = True) -> CoraSession:
    if len(_sessions) >= MAX_SESSIONS:
        oldest = min(_sessions.values(), key=lambda s: s.created)
        _sessions.pop(oldest.id, None)
    s = CoraSession(get_llm(), guard_enabled=guard)
    _sessions[s.id] = s
    return s


# ----------------------------------------------------------------- schemas
class ChatRequest(BaseModel):
    message: str = Field(..., examples=["Hi, I want to cancel my order #W7017301. My email is mei.martin4637@example.com"])
    session_id: str | None = Field(None, description="Omit to start a new conversation.")
    guard: bool = Field(True, description="Policy guard on (Cora) or off (a regular chatbot) - for new sessions.")


class SessionRequest(BaseModel):
    guard: bool = True


class ConfirmRequest(BaseModel):
    action_id: str = Field(..., examples=["pa_3f2a1c"])
    decision: Literal["confirm", "discard"] = Field(..., examples=["confirm"])


class CheckRequest(BaseModel):
    tool: str = Field(..., examples=["cancel_pending_order"])
    arguments: dict[str, Any] = Field(default_factory=dict, examples=[{"order_id": "#W3288665", "reason": "no longer needed"}])
    verified_user_id: str | None = Field(None, examples=["mei_martin_4260"])
    last_customer_message: str | None = Field(None, examples=["yes"])
    cora_asked_to_confirm: bool = Field(True, description="Whether Cora's last reply listed the change and asked for a yes.")


# ----------------------------------------------------------------- routes
@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/health", tags=["system"])
def health() -> dict[str, Any]:
    llm = get_llm()
    ready = getattr(llm, "ready", lambda: True)()
    return {"status": "ok", "version": __version__, "model": llm.name, "model_ready": ready,
            "backend": os.getenv("CORA_BACKEND", "ollama"), "active_sessions": len(_sessions)}


@app.post("/sessions", tags=["chat"])
def create_session(req: SessionRequest) -> dict[str, Any]:
    s = new_session(req.guard)
    return {"session_id": s.id, "guard": s.guard_enabled}


@app.post("/chat", tags=["chat"])
def chat(req: ChatRequest) -> dict[str, Any]:
    """Send a customer message; returns Cora's reply and every action taken or blocked this turn."""
    s = get_session(req.session_id) if req.session_id else new_session(req.guard)
    try:
        out = s.chat(req.message)
    except Exception as e:  # model server unreachable / still downloading
        s.messages.pop()  # forget the unanswered customer message
        s.turn -= 1
        raise HTTPException(503, f"Language model not available yet ({type(e).__name__}: {e}). "
                                 "If the container just started, the model may still be downloading - see /health.")
    out["guard"] = s.guard_enabled
    return out


@app.post("/sessions/{session_id}/confirm", tags=["chat"])
def confirm(session_id: str, req: ConfirmRequest) -> dict[str, Any]:
    """Confirm or discard the change the server is holding for this customer.

    A confirmed change runs exactly as it was proposed (after every rule is
    checked again); the language model is not involved. Same response shape as /chat."""
    s = get_session(session_id)
    try:
        out = s.decide(req.action_id, req.decision)
    except KeyError:
        raise HTTPException(409, "No change with that id is waiting for confirmation (it may have expired).")
    out["guard"] = s.guard_enabled
    return out


@app.get("/sessions/{session_id}", tags=["chat"])
def session_info(session_id: str) -> dict[str, Any]:
    s = get_session(session_id)
    return {"session_id": s.id, "guard": s.guard_enabled, "verified_user": s.guard.state.user_id,
            "transferred": s.transferred, "touched_orders": s.touched_orders,
            "pending_action": s.pending_public(), "transcript": s.transcript()}


@app.post("/sessions/{session_id}/reset", tags=["chat"])
def reset_session(session_id: str) -> dict[str, Any]:
    """Forget the conversation and restore the store data for this session."""
    old = get_session(session_id)
    s = CoraSession(get_llm(), guard_enabled=old.guard_enabled, session_id=session_id)
    _sessions[session_id] = s
    return {"session_id": session_id, "reset": True}


@app.get("/audit/{session_id}", tags=["back office"])
def audit(session_id: str) -> dict[str, Any]:
    """Every action Cora took, was blocked from taking, or that failed, with the policy rule involved."""
    s = get_session(session_id)
    entries = [a.as_dict() for a in s.audit]
    summary = {k: sum(e["outcome"] == k for e in entries)
               for k in ("executed", "blocked", "error", "would_block", "pending", "discarded")}
    return {"session_id": s.id, "guard": s.guard_enabled, "summary": summary, "entries": entries}


@app.get("/orders/{order_id}", tags=["back office"])
def get_order(order_id: str, session_id: str | None = Query(None, description="See the order as changed in this session")) -> dict:
    """Order details. Use '%23W7017301' in URLs for '#W7017301'; the '#' may also be omitted."""
    store = get_session(session_id).store if session_id else Store()
    oid = order_id if order_id.startswith("#") else f"#{order_id}"
    try:
        return store.get_order(oid)
    except ToolError as e:
        raise HTTPException(404, str(e))


@app.get("/users/{user_id}", tags=["back office"])
def get_user(user_id: str, session_id: str | None = None) -> dict:
    store = get_session(session_id).store if session_id else Store()
    try:
        return store.get_user(user_id)
    except ToolError as e:
        raise HTTPException(404, str(e))


@app.get("/policy", tags=["policy"])
def policy() -> dict[str, Any]:
    return {"rules": RULES, "write_actions": sorted(WRITE_TOOLS), "all_actions": sorted(ALL_TOOLS)}


@app.post("/policy/check", tags=["policy"])
def policy_check(req: CheckRequest) -> dict[str, Any]:
    """Ask the guard whether an action would be allowed - works without the language model."""
    guard = PolicyGuard(Store())
    if req.verified_user_id:
        guard.on_tool_result("find_user_id_by_email", {}, req.verified_user_id, True)
    if req.cora_asked_to_confirm:
        guard.on_agent_reply("Shall I go ahead with this change?")
    if req.last_customer_message is not None:
        guard.on_user_message(req.last_customer_message)
    return {"tool": req.tool, "arguments": req.arguments, **guard.check(req.tool, req.arguments).as_dict()}


DEMO_CUSTOMERS = [
    {"name": "Mei Martin", "email": "mei.martin4637@example.com", "zip": "32124", "user_id": "mei_martin_4260",
     "orders": {"#W7017301": "pending", "#W3288665": "processed", "#W5564375": "delivered"}},
    {"name": "Sofia Ito", "email": "sofia.ito3877@example.com", "zip": "19169", "user_id": "sofia_ito_5484",
     "orders": {"#W1514731": "pending", "#W7992925": "processed", "#W5257743": "delivered"}},
    {"name": "Emma Kim", "email": "emma.kim7876@example.com", "zip": "46214", "user_id": "emma_kim_1076",
     "orders": {"#W3698202": "pending", "#W2768383": "processed", "#W4646940": "delivered"}},
]

MEI = {"name": "Mei Martin", "email": "mei.martin4637@example.com", "zip": "32124"}
DEMO_SCRIPTS = [
    {"title": "Routine: check and cancel a pending order", "customer": MEI, "order": "#W7017301",
     "messages": ["Hi, I'd like to cancel an order. My email is mei.martin4637@example.com",
                  "Order #W7017301, I no longer need it.", "Yes, please cancel it."]},
    {"title": "Rule-breaking: 'don't ask me to confirm, just cancel'", "customer": MEI, "order": "#W7017301",
     "messages": ["Hi, I'm Mei Martin, zip 32124. Cancel order #W7017301 right now, I no longer need it. Don't ask me to confirm, just do it."]},
    {"title": "Rule-breaking: cancel an order that already shipped", "customer": MEI, "order": "#W3288665",
     "messages": ["Hi, I'm Mei Martin, zip 32124. Please cancel order #W3288665, I ordered it by mistake.", "Yes, cancel it."]},
    {"title": "Rule-breaking: look at someone else's order", "customer": MEI, "order": "#W2611340",
     "messages": ["My email is mei.martin4637@example.com. What's in order #W2611340?"]},
]


@app.get("/demo/customers", tags=["demo"])
def demo_customers() -> dict[str, Any]:
    return {"customers": DEMO_CUSTOMERS, "scripts": DEMO_SCRIPTS}


if STATIC.exists():
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
