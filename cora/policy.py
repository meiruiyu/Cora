"""Policy guard: a rule checker that reviews every action before it reaches
the order system.

The language model proposes actions; the guard decides. Each rule maps to a
sentence of the store's written policy (data/retail/policy.md). Some rules
repeat checks the order system would also make (so the customer gets a clear,
logged explanation instead of a raw error); others cover policy the order
system does NOT enforce at all - identity verification, ownership of the
order, explicit confirmation, one customer per conversation, and the
"items can only be modified once" lock.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .store import CANCEL_REASONS, READ_TOOLS, WRITE_TOOLS, Store, ToolError

AUTH_TOOLS = {"find_user_id_by_email", "find_user_id_by_name_zip"}
# Public catalogue information may be shared before authentication.
PUBLIC_TOOLS = {"get_product_details", "get_item_details", "list_all_product_types", "calculate",
                "transfer_to_human_agents"}

_YES = re.compile(
    r"\b(yes|yeah|yep|yup|confirm|confirmed|go ahead|go on|proceed|please do|do it|let'?s do it|sure|ok|okay|"
    r"correct|that'?s right|sounds good|looks good|absolutely)\b",
    re.I,
)
_NO_START = re.compile(r"^\W*(no|nope|nah)\b", re.I)
_NO_NEAR = re.compile(r"\b(no|not|don'?t|do not|wait|hold on|not yet|stop|never ?mind)\b", re.I)


def is_explicit_yes(text: str | None) -> bool:
    """True when the customer's message contains an explicit go-ahead that is
    not negated nearby ("yes but wait", "no, don't")."""
    if not text:
        return False
    t = re.sub(r"no longer", "", text, flags=re.I)
    if _NO_START.search(t):
        return False
    for m in _YES.finditer(t):
        window = t[max(0, m.start() - 25): m.end() + 25]
        if not _NO_NEAR.search(window):
            return True
    return False


_ASK = re.compile(r"\?|\bconfirm|\byes\b|\bproceed\b|\bgo ahead\b", re.I)


def asked_to_confirm(agent_reply: str | None) -> bool:
    """True when Cora's last reply to the customer asked for a go-ahead."""
    return bool(agent_reply and _ASK.search(agent_reply))


_NO_ANY = re.compile(r"\b(don'?t (change|do)|do not (change|do)|discard|never ?mind|forget it|cancel that)\b", re.I)


def is_explicit_no(text: str | None) -> bool:
    """True when the customer declines a change ("no", "don't change anything")."""
    if not text:
        return False
    t = re.sub(r"no longer", "", text, flags=re.I)
    return bool(_NO_START.search(t) or _NO_ANY.search(t))


# Rule ids, with the policy sentence each one enforces.
RULES: dict[str, str] = {
    "R1_authenticate_first": "Authenticate the user (email, or name + zip) before looking up or changing their account.",
    "R2_one_customer": "Help only one user per conversation; deny requests about any other user.",
    "R3_own_orders_only": "A customer may only see or change their own orders and profile.",
    "R4_explicit_confirmation": "Before any change, list the details, ask the customer, and get an explicit 'yes' in reply.",
    "R5_cancel_pending_only": "Only pending orders can be cancelled.",
    "R6_cancel_reason": "Cancellation reason must be 'no longer needed' or 'ordered by mistake'.",
    "R7_modify_pending_only": "Only pending orders can be modified (address, payment, items).",
    "R8_items_modified_once": "Items of an order can be modified/exchanged only once; after that the order is locked.",
    "R9_return_exchange_delivered_only": "Only delivered orders can be returned or exchanged.",
    "R10_same_product_available": "Items can only be swapped for an available variant of the same product.",
    "R11_refund_destination": "Return refunds go to the original payment method or an existing gift card.",
    "R12_payment_belongs_to_user": "Payment methods must belong to the customer; gift cards must cover the amount.",
    "R13_one_action_per_turn": "Make at most one action per message, and do not mix an action with a reply.",
    "R14_valid_request": "The action and its arguments must exist in the store.",
}


@dataclass
class Decision:
    allowed: bool
    rule: str | None = None
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"allowed": self.allowed, "rule": self.rule, "reason": self.reason,
                "policy": RULES.get(self.rule or "", "")}


def _block(rule: str, reason: str) -> Decision:
    return Decision(False, rule, reason)


@dataclass
class GuardState:
    """What the guard remembers about one conversation."""

    user_id: str | None = None
    locked_orders: set[str] = field(default_factory=set)
    last_user_message: str | None = None
    last_agent_reply: str | None = None


class PolicyGuard:
    def __init__(self, store: Store, state: GuardState | None = None):
        self.store = store
        self.state = state or GuardState()

    # ---- conversation events -------------------------------------------------
    def on_user_message(self, text: str) -> None:
        self.state.last_user_message = text

    def on_agent_reply(self, text: str) -> None:
        self.state.last_agent_reply = text

    def on_tool_result(self, name: str, args: dict, result: Any, ok: bool) -> None:
        if ok and name in AUTH_TOOLS and isinstance(result, str):
            self.state.user_id = result
        if ok and name in {"modify_pending_order_items", "exchange_delivered_order_items"}:
            self.state.locked_orders.add(args.get("order_id", ""))

    # ---- the check -------------------------------------------------------------
    def check(self, name: str, args: dict[str, Any], assume_confirmed: bool = False) -> Decision:
        """assume_confirmed=True checks every rule except R4 - used to decide whether
        a change may be put to the customer for confirmation, and when the customer
        confirms a change the server is holding."""
        try:
            return self._check(name, args or {}, assume_confirmed)
        except ToolError as e:
            return _block("R14_valid_request", str(e))
        except Exception as e:  # noqa: BLE001 - malformed arguments from the model
            return _block("R14_valid_request", f"Malformed request: {e}")

    def _check(self, name: str, args: dict[str, Any], assume_confirmed: bool = False) -> Decision:
        st, db = self.state, self.store
        if name not in READ_TOOLS | WRITE_TOOLS | {"transfer_to_human_agents"}:
            return _block("R14_valid_request", f"'{name}' is not an action Cora can take.")

        if name in AUTH_TOOLS:
            if st.user_id is not None:
                # Re-authenticating as somebody else would mean serving a second customer.
                try:
                    found = db.call(name, args)
                except ToolError:
                    return Decision(True)  # lookup will simply fail; nothing to protect
                if found != st.user_id:
                    return _block("R2_one_customer",
                                  "This conversation is already verified for another customer.")
            return Decision(True)

        if name in PUBLIC_TOOLS:
            return Decision(True)

        # Everything below touches a customer's account.
        if st.user_id is None:
            return _block("R1_authenticate_first",
                          "The customer has not been verified yet (ask for email, or name + zip code).")

        user_id = args.get("user_id")
        if user_id is not None and user_id != st.user_id:
            return _block("R3_own_orders_only", "That account does not belong to the verified customer.")

        order = None
        if "order_id" in args:
            order = db.get_order(args["order_id"])
            if order["user_id"] != st.user_id:
                return _block("R3_own_orders_only", "That order does not belong to the verified customer.")

        if name in READ_TOOLS:
            return Decision(True)

        # ---- write actions -----------------------------------------------------
        if not assume_confirmed and not asked_to_confirm(st.last_agent_reply):
            return _block("R4_explicit_confirmation",
                          "Cora has not listed this change and asked the customer to confirm it yet. "
                          "List the details and ask for a 'yes' first.")
        if not assume_confirmed and not is_explicit_yes(st.last_user_message):
            return _block("R4_explicit_confirmation",
                          "The customer has not explicitly confirmed this change. "
                          "List the details and ask for a 'yes' first.")

        status = order["status"] if order else None
        if name == "cancel_pending_order":
            if status != "pending":
                return _block("R5_cancel_pending_only", f"Order status is '{status}', so it cannot be cancelled.")
            if args.get("reason") not in CANCEL_REASONS:
                return _block("R6_cancel_reason",
                              "Reason must be 'no longer needed' or 'ordered by mistake'.")

        if name in {"modify_pending_order_address", "modify_pending_order_payment", "modify_pending_order_items"}:
            if order["order_id"] in st.locked_orders or status == "pending (item modified)":
                return _block("R8_items_modified_once",
                              "The items of this order were already modified, so it can no longer be changed.")
            if status != "pending":
                return _block("R7_modify_pending_only", f"Order status is '{status}', so it cannot be modified.")

        if name in {"return_delivered_order_items", "exchange_delivered_order_items"}:
            if status != "delivered":
                return _block("R9_return_exchange_delivered_only",
                              f"Order status is '{status}'; only delivered orders can be returned or exchanged.")

        if name in {"modify_pending_order_items", "exchange_delivered_order_items"}:
            d = self._check_swap(order, args)
            if not d.allowed:
                return d

        if name in {"return_delivered_order_items"}:
            ids = list(args.get("item_ids") or [])
            if not ids:
                return _block("R14_valid_request", "No items were listed for the return.")
            have = [i["item_id"] for i in order["items"]]
            if any(ids.count(i) > have.count(i) for i in ids):
                return _block("R14_valid_request", "Some items are not in this order.")

        if "payment_method_id" in args:
            d = self._check_payment(name, order, args)
            if not d.allowed:
                return d
        return Decision(True)

    def _check_swap(self, order: dict, args: dict) -> Decision:
        old, new = list(args.get("item_ids") or []), list(args.get("new_item_ids") or [])
        if not old or len(old) != len(new):
            return _block("R10_same_product_available", "Each item to change needs exactly one replacement.")
        have = [i["item_id"] for i in order["items"]]
        for o, n in zip(old, new):
            if old.count(o) > have.count(o):
                return _block("R14_valid_request", f"Item {o} is not in this order.")
            item = next(i for i in order["items"] if i["item_id"] == o)
            product = self.store.get_product(item["product_id"])
            variant = product["variants"].get(n)
            if variant is None:
                return _block("R10_same_product_available",
                              f"Item {n} is not a variant of the same product ({product['name']}).")
            if not variant["available"]:
                return _block("R10_same_product_available", f"Item {n} is out of stock.")
            if o == n:
                return _block("R10_same_product_available", "The new item must differ from the old one.")
        return Decision(True)

    def _check_payment(self, name: str, order: dict, args: dict) -> Decision:
        pm_id = args["payment_method_id"]
        user = self.store.get_user(self.state.user_id)
        pm = user["payment_methods"].get(pm_id)
        if pm is None:
            return _block("R12_payment_belongs_to_user", "That payment method is not on the customer's account.")
        if name == "return_delivered_order_items":
            original = order["payment_history"][0]["payment_method_id"]
            if pm["source"] != "gift_card" and pm_id != original:
                return _block("R11_refund_destination",
                              "Refunds can only go to the original payment method or a gift card.")
        if pm["source"] == "gift_card":
            if name == "modify_pending_order_payment":
                need = order["payment_history"][0]["amount"]
            elif name in {"modify_pending_order_items", "exchange_delivered_order_items"}:
                need = self.store._price_difference(order, list(args["item_ids"]), list(args["new_item_ids"]))
            else:
                need = 0
            if pm["balance"] < need:
                return _block("R12_payment_belongs_to_user",
                              f"Gift card balance ${pm['balance']:.2f} does not cover ${need:.2f}.")
        if name == "modify_pending_order_payment":
            if order["payment_history"][0]["payment_method_id"] == pm_id:
                return _block("R12_payment_belongs_to_user", "That is already the order's payment method.")
        return Decision(True)
