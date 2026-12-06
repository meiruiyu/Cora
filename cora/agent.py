"""Cora's conversation loop.

For each customer message the model may take several steps: look something
up, read the result, then reply. Every proposed action passes through the
policy guard first; blocked actions never reach the order system, and every
action - executed, blocked or failed - is written to the audit log.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .llm import LLM
from .policy import PolicyGuard, RULES, asked_to_confirm, is_explicit_no, is_explicit_yes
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
    outcome: str  # executed | blocked | error | would_block (guard off) | pending | discarded
    rule: str | None = None
    reason: str = ""
    result: str = ""
    action_id: str | None = None            # set for changes held for the customer's confirmation
    confirmed_by_customer: bool = False     # executed from a held change after the customer confirmed
    ts: float = field(default_factory=time.time)

    def as_dict(self) -> dict[str, Any]:
        d = self.__dict__.copy()
        d["policy"] = RULES.get(self.rule or "", "")
        d["is_write"] = self.tool in WRITE_TOOLS
        return d


def describe_action(name: str, args: dict[str, Any]) -> str:
    """Plain-English description of a change, for confirmation questions."""
    oid = args.get("order_id", "")
    if name == "cancel_pending_order":
        return f"cancel order {oid} (reason: {args.get('reason', '?')})"
    if name == "modify_pending_order_address":
        return f"change the shipping address of order {oid} to {args.get('address1', '')}, {args.get('city', '')}"
    if name == "modify_pending_order_items":
        return f"swap items {', '.join(args.get('item_ids') or [])} in order {oid} for {', '.join(args.get('new_item_ids') or [])}"
    if name == "modify_pending_order_payment":
        return f"pay for order {oid} with {args.get('payment_method_id', '')}"
    if name == "modify_user_address":
        return f"change your default address to {args.get('address1', '')}, {args.get('city', '')}"
    if name == "return_delivered_order_items":
        return f"return items {', '.join(args.get('item_ids') or [])} from order {oid}, refunded to {args.get('payment_method_id', '')}"
    if name == "exchange_delivered_order_items":
        return f"exchange items {', '.join(args.get('item_ids') or [])} in order {oid} for {', '.join(args.get('new_item_ids') or [])}"
    return name.replace("_", " ")


def guard_reply(name: str, args: dict[str, Any], rule: str | None, reason: str) -> str:
    """What Cora says when the model keeps trying an action the guard blocks."""
    if rule == "R4_explicit_confirmation":
        return confirmation_question(name, args)
    if rule == "R1_authenticate_first":
        return ("Before I can look up or change anything, I need to verify your identity. "
                "Could you share your email address, or your first name, last name and zip code?")
    return f"I'm sorry, I can't do that. {reason}"


def confirmation_question(name: str, args: dict[str, Any]) -> str:
    return f"Before I make this change, please confirm: {describe_action(name, args)}. Shall I proceed (yes/no)?"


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
        # A change the model proposed that the server holds until the customer confirms it.
        self.pending: dict[str, Any] | None = None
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
            if decision.rule == "R4_explicit_confirmation" and self.guard.check(name, args, assume_confirmed=True).allowed:
                # Allowed except for the customer's go-ahead: hold it and ask the customer.
                self._hold(name, args)
                return ("PENDING: this change is held by the server until the customer confirms it. "
                        "The customer has been asked. Do not call the action again.")
            self._log(tool=name, arguments=args, outcome="blocked", rule=decision.rule, reason=decision.reason)
            return (f"BLOCKED by store policy ({decision.rule}): {decision.reason} "
                    "The action was not performed. Explain this to the customer.")
        return self._execute(name, args, decision)

    def _execute(self, name: str, args: dict[str, Any], decision, confirmed: bool = False,
                 action_id: str | None = None) -> str:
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
                  result=text[:300], action_id=action_id, confirmed_by_customer=confirmed and ok)
        return text

    # ---- changes held for the customer's confirmation ---------------------------
    def _state_hash(self, args: dict[str, Any]) -> str:
        """Fingerprint of the records a change touches, so a stale confirmation is refused."""
        parts = []
        if args.get("order_id") in self.store.db["orders"]:
            parts.append(self.store.db["orders"][args["order_id"]])
        if self.guard.state.user_id in self.store.db["users"]:
            parts.append(self.store.db["users"][self.guard.state.user_id])
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    def _hold(self, name: str, args: dict[str, Any]) -> None:
        self.pending = {"id": "pa_" + uuid.uuid4().hex[:6], "tool": name, "arguments": args,
                        "summary": describe_action(name, args), "state_hash": self._state_hash(args)}
        self._log(tool=name, arguments=args, outcome="pending", rule="R4_explicit_confirmation",
                  reason="Held by the server until the customer confirms.", action_id=self.pending["id"])

    def pending_public(self) -> dict[str, Any] | None:
        if not self.pending:
            return None
        return {k: self.pending[k] for k in ("id", "tool", "arguments", "summary")}

    def _discard(self, why: str) -> None:
        p, self.pending = self.pending, None
        if p:
            self._log(tool=p["tool"], arguments=p["arguments"], outcome="discarded", reason=why, action_id=p["id"])

    def _confirm_pending(self) -> str:
        """Run the held change exactly as proposed, after re-checking every rule."""
        p, self.pending = self.pending, None
        name, args = p["tool"], p["arguments"]
        if self._state_hash(args) != p["state_hash"]:
            self._log(tool=name, arguments=args, outcome="discarded", action_id=p["id"],
                      reason="The order changed after the change was proposed.")
            return "That order has changed since I proposed the change, so I did not make it. Could you tell me again what you need?"
        decision = self.guard.check(name, args, assume_confirmed=True)
        if not decision.allowed:
            self._log(tool=name, arguments=args, outcome="blocked", rule=decision.rule,
                      reason=decision.reason, action_id=p["id"])
            return f"I'm sorry, I can't do that. {decision.reason}"
        self.messages.append({"role": "assistant", "content": format_tool_call(name, args)})
        result = self._execute(name, args, decision, confirmed=True, action_id=p["id"])
        self.messages.append({"role": "user", "content": format_tool_response(result)})
        if result.startswith("Error"):
            return f"I couldn't complete that: {result[len('Error: '):]}"
        status = ""
        if args.get("order_id") in self.store.db["orders"]:
            status = f" Order {args['order_id']} is now '{self.store.db['orders'][args['order_id']]['status']}'."
        return f"Done: {p['summary']}.{status} Is there anything else I can help you with?"

    def decide(self, action_id: str, decision: str) -> dict[str, Any]:
        """Customer clicked Confirm or Discard for a held change."""
        if not self.pending or self.pending["id"] != action_id:
            raise KeyError(action_id)
        self.turn += 1
        start = len(self.audit)
        if decision == "confirm":
            text = "Yes, please go ahead."
            self.messages.append({"role": "user", "content": text})
            self.guard.on_user_message(text)
            reply = self._confirm_pending()
        else:
            text = "No, please don't change anything."
            self.messages.append({"role": "user", "content": text})
            self.guard.on_user_message(text)
            self._discard("The customer declined.")
            reply = "OK, I won't make that change. Is there anything else I can help you with?"
        return self._finish(reply, start)

    # ------------------------------------------------------------------
    def chat(self, user_text: str) -> dict[str, Any]:
        self.turn += 1
        self.messages.append({"role": "user", "content": user_text})
        self.guard.on_user_message(user_text)
        start_audit = len(self.audit)
        reply = None
        blocked: dict[str, Any] | None = None  # the last action the guard blocked in this turn
        if self.pending:
            if is_explicit_no(user_text):
                self._discard("The customer declined.")
                return self._finish("OK, I won't make that change. Is there anything else I can help you with?",
                                    start_audit)
            if is_explicit_yes(user_text):
                return self._finish(self._confirm_pending(), start_audit)
            self._discard("The customer moved on to something else.")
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
            if result.startswith("PENDING"):
                reply = confirmation_question(call["name"], call["arguments"])
                break
            if result.startswith("BLOCKED"):
                if blocked is not None:  # second blocked attempt: answer from the guard's verdict
                    last = self.audit[-1]
                    reply = guard_reply(call["name"], call["arguments"], last.rule, last.reason)
                    break
                blocked = {"name": call["name"], "arguments": call["arguments"]}
            if call["name"] == "transfer_to_human_agents" and not result.startswith(("BLOCKED", "Error")):
                self.transferred = True
                reply = TRANSFER_MESSAGE
                break
        if reply is None and blocked is not None:
            last = next(a for a in reversed(self.audit) if a.outcome == "blocked")
            reply = guard_reply(blocked["name"], blocked["arguments"], last.rule, last.reason)
        if reply is None:
            reply = FALLBACK_REPLY
        return self._finish(reply, start_audit)

    def _finish(self, reply: str, start_audit: int) -> dict[str, Any]:
        self.messages.append({"role": "assistant", "content": reply})
        self.guard.on_agent_reply(reply)
        return {
            "session_id": self.id,
            "reply": reply,
            "actions": [a.as_dict() for a in self.audit[start_audit:]],
            "verified_user": self.guard.state.user_id,
            "transferred": self.transferred,
            # same check the guard uses for rule R4: did Cora just ask the customer to confirm?
            "awaiting_confirmation": self.pending is not None or asked_to_confirm(reply),
            # a change the server holds until the customer confirms it (null when none)
            "pending_action": self.pending_public(),
        }

    def transcript(self) -> list[dict[str, str]]:
        return self.messages[1:]
