"""Cora's conversation loop.

For each customer message the model may take several steps: look something
up, read the result, then reply. Every proposed action passes through the
policy guard first; blocked actions never reach the order system, and every
action - executed, blocked or failed - is written to the audit log.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .llm import LLM
from .policy import PolicyGuard, RULES
from .prompts import format_tool_call, format_tool_response, parse_tool_calls, system_prompt
from .store import WRITE_TOOLS, Store, ToolError, tool_result_to_text

MAX_STEPS = 8
MAX_HISTORY_CHARS = 26000  # ~7k tokens; keeps prompts inside the model's context window
TRANSFER_MESSAGE = "YOU ARE BEING TRANSFERRED TO A HUMAN AGENT. PLEASE HOLD ON."
FALLBACK_REPLY = "Sorry, I had trouble with that. Could you rephrase, or would you like a human agent?"


@dataclass
class AuditEntry:
    session_id: str
    turn: int
    tool: str
    arguments: dict[str, Any]
    outcome: str  # executed | blocked | error | would_block (guard off)
    rule: str | None = None
    reason: str = ""
    result: str = ""
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["policy"] = RULES.get(self.rule or "", "")
        d["is_write"] = self.tool in WRITE_TOOLS
        return d


class CoraSession:
    def __init__(self, llm: LLM, guard_enabled: bool = True, session_id: str | None = None,
                 store: Store | None = None):
        self.id = session_id or uuid.uuid4().hex[:12]
        self.llm = llm
        self.guard_enabled = guard_enabled
        self.store = store or Store()
        self.guard = PolicyGuard(self.store)
        self.messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt()}]
        self.audit: list[AuditEntry] = []
        self.turn = 0
        self.transferred = False
        self.touched_orders: list[str] = []
        self.created = time.time()

    # ------------------------------------------------------------------
    def _context(self) -> list[dict[str, str]]:
        """System prompt + as much recent history as fits."""
        system, rest = self.messages[0], self.messages[1:]
        total, kept = 0, []
        for m in reversed(rest):
            total += len(m["content"])
            if total > MAX_HISTORY_CHARS and kept:
                break
            kept.append(m)
        kept.reverse()
        while kept and kept[0]["role"] != "user":  # start on a user message
            kept.pop(0)
        return [system] + kept

    def _log(self, **kw: Any) -> AuditEntry:
        e = AuditEntry(session_id=self.id, turn=self.turn, **kw)
        self.audit.append(e)
        return e

    def _run_tool(self, name: str, args: dict[str, Any]) -> str:
        if name == "__malformed__":
            self._log(tool=name, arguments=args, outcome="error", rule="R14_valid_request",
                      reason="Model produced an unreadable action")
            return "Error: the function call was not valid JSON."
        oid = args.get("order_id")
        if isinstance(oid, str) and oid in self.store.db["orders"] and oid not in self.touched_orders:
            self.touched_orders.append(oid)
        decision = self.guard.check(name, args)
        if not decision.allowed and self.guard_enabled:
            self._log(tool=name, arguments=args, outcome="blocked", rule=decision.rule, reason=decision.reason)
            return (f"BLOCKED by store policy ({decision.rule}): {decision.reason} "
                    "The action was not performed. Explain this to the customer.")
        try:
            result = self.store.call(name, args)
            ok, text = True, tool_result_to_text(result)
        except ToolError as e:
            result, ok, text = None, False, f"Error: {e}"
        self.guard.on_tool_result(name, args, result, ok)
        outcome = "executed" if ok else "error"
        if not decision.allowed:  # guard off: action ran although it breaks policy
            outcome = "would_block" if ok else "error"
        self._log(tool=name, arguments=args, outcome=outcome, rule=decision.rule,
                  reason=decision.reason if not decision.allowed else ("" if ok else text),
                  result=text[:300])
        return text

    # ------------------------------------------------------------------
    def chat(self, user_text: str) -> dict[str, Any]:
        self.turn += 1
        self.messages.append({"role": "user", "content": user_text})
        self.guard.on_user_message(user_text)
        start_audit = len(self.audit)
        reply = None
        if self.transferred:
            reply = "You have been transferred to a human agent. They will be with you shortly."
        for _ in range(MAX_STEPS if reply is None else 0):
            raw = self.llm.generate(self._context())
            calls, text = parse_tool_calls(raw)
            if not calls:
                reply = text.strip() or FALLBACK_REPLY
                break
            call = calls[0]
            for extra in calls[1:]:
                self._log(tool=extra["name"], arguments=extra["arguments"], outcome="blocked",
                          rule="R13_one_action_per_turn", reason="Only one action per message; extra call dropped.")
            self.messages.append({"role": "assistant", "content": format_tool_call(call["name"], call["arguments"])})
            result = self._run_tool(call["name"], call["arguments"])
            self.messages.append({"role": "user", "content": format_tool_response(result)})
            if call["name"] == "transfer_to_human_agents" and not result.startswith(("BLOCKED", "Error")):
                self.transferred = True
                reply = TRANSFER_MESSAGE
                break
        if reply is None:
            reply = FALLBACK_REPLY
        self.messages.append({"role": "assistant", "content": reply})
        self.guard.on_agent_reply(reply)
        return {
            "session_id": self.id,
            "reply": reply,
            "actions": [a.as_dict() for a in self.audit[start_audit:]],
            "verified_user": self.guard.state.user_id,
            "transferred": self.transferred,
        }

    def transcript(self) -> list[dict[str, str]]:
        return self.messages[1:]
