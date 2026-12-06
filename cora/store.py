"""The online store Cora works for: customers, products and orders.

The data and the business logic of each action are ported from the τ²-bench
retail domain (Barres et al., 2025, MIT License,
github.com/sierra-research/tau2-bench). The store keeps its state in memory so
each chat session can work on its own copy and be reset at any time.
"""

from __future__ import annotations

import copy
import json
import unicodedata
from pathlib import Path
from typing import Any, Callable

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "retail"

READ_TOOLS = {
    "find_user_id_by_email",
    "find_user_id_by_name_zip",
    "get_user_details",
    "get_order_details",
    "get_product_details",
    "get_item_details",
    "list_all_product_types",
    "calculate",
}
WRITE_TOOLS = {
    "cancel_pending_order",
    "modify_pending_order_address",
    "modify_pending_order_items",
    "modify_pending_order_payment",
    "modify_user_address",
    "return_delivered_order_items",
    "exchange_delivered_order_items",
}
OTHER_TOOLS = {"transfer_to_human_agents"}
ALL_TOOLS = READ_TOOLS | WRITE_TOOLS | OTHER_TOOLS

CANCEL_REASONS = {"no longer needed", "ordered by mistake"}


class ToolError(ValueError):
    """Raised when the order system itself rejects a request."""


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", str(text)).casefold().strip()


_BASE_DB_CACHE: dict[str, Any] | None = None


def load_base_db() -> dict[str, Any]:
    global _BASE_DB_CACHE
    if _BASE_DB_CACHE is None:
        with open(DATA_DIR / "db.json", encoding="utf-8") as f:
            _BASE_DB_CACHE = json.load(f)
    return _BASE_DB_CACHE


def load_policy() -> str:
    return (DATA_DIR / "policy.md").read_text(encoding="utf-8")


class Store:
    """An in-memory copy of the store database plus the actions on it."""

    def __init__(self, db: dict[str, Any] | None = None):
        self.db = copy.deepcopy(db if db is not None else load_base_db())

    # ------------------------------------------------------------------ lookup
    def get_order(self, order_id: str) -> dict:
        order = self.db["orders"].get(order_id)
        if order is None:
            raise ToolError("Order not found")
        return order

    def get_user(self, user_id: str) -> dict:
        user = self.db["users"].get(user_id)
        if user is None:
            raise ToolError("User not found")
        return user

    def get_product(self, product_id: str) -> dict:
        product = self.db["products"].get(product_id)
        if product is None:
            raise ToolError("Product not found")
        return product

    def get_variant(self, product_id: str, item_id: str) -> dict:
        product = self.get_product(product_id)
        variant = product["variants"].get(item_id)
        if variant is None:
            raise ToolError("Variant not found")
        return variant

    def find_item(self, item_id: str) -> tuple[dict, dict]:
        for product in self.db["products"].values():
            if item_id in product["variants"]:
                return product, product["variants"][item_id]
        raise ToolError("Item not found")

    def get_payment_method(self, user_id: str, payment_method_id: str) -> dict:
        user = self.get_user(user_id)
        pm = user["payment_methods"].get(payment_method_id)
        if pm is None:
            raise ToolError("Payment method not found")
        return pm

    # ------------------------------------------------------------------ tools
    def call(self, name: str, arguments: dict[str, Any]) -> Any:
        if name not in ALL_TOOLS:
            raise ToolError(f"Unknown tool: {name}")
        fn: Callable[..., Any] = getattr(self, name)
        try:
            return fn(**arguments)
        except TypeError as e:  # wrong / missing arguments
            raise ToolError(f"Invalid arguments for {name}: {e}") from e

    # read tools
    def find_user_id_by_email(self, email: str) -> str:
        matches = [uid for uid, u in self.db["users"].items() if _fold(u["email"]) == _fold(email)]
        if len(matches) == 1:
            return matches[0]
        raise ToolError("User lookup is ambiguous" if matches else "User not found")

    def find_user_id_by_name_zip(self, first_name: str, last_name: str, zip: str) -> str:
        matches = [
            uid
            for uid, u in self.db["users"].items()
            if _fold(u["name"]["first_name"]) == _fold(first_name)
            and _fold(u["name"]["last_name"]) == _fold(last_name)
            and u["address"]["zip"] == str(zip).strip()
        ]
        if len(matches) == 1:
            return matches[0]
        raise ToolError("User lookup is ambiguous" if matches else "User not found")

    def get_user_details(self, user_id: str) -> dict:
        return self.get_user(user_id)

    def get_order_details(self, order_id: str) -> dict:
        return self.get_order(order_id)

    def get_product_details(self, product_id: str) -> dict:
        return self.get_product(product_id)

    def get_item_details(self, item_id: str) -> dict:
        return self.find_item(item_id)[1]

    def list_all_product_types(self) -> str:
        return json.dumps({p["name"]: p["product_id"] for p in self.db["products"].values()}, sort_keys=True)

    def calculate(self, expression: str) -> str:
        if not all(c in "0123456789+-*/(). " for c in expression):
            raise ToolError("Invalid characters in expression")
        try:
            return str(round(float(eval(expression, {"__builtins__": None}, {})), 2))
        except Exception as e:  # noqa: BLE001
            raise ToolError(f"Invalid expression: {e}") from e

    def transfer_to_human_agents(self, summary: str) -> str:
        return "Transfer successful"

    # write tools
    def cancel_pending_order(self, order_id: str, reason: str) -> dict:
        order = self.get_order(order_id)
        if order["status"] != "pending":
            raise ToolError("Non-pending order cannot be cancelled")
        if reason not in CANCEL_REASONS:
            raise ToolError("Invalid reason")
        refunds = []
        for payment in order["payment_history"]:
            pm = self.get_payment_method(order["user_id"], payment["payment_method_id"])
            refunds.append({"transaction_type": "refund", "amount": payment["amount"],
                            "payment_method_id": payment["payment_method_id"]})
            if pm["source"] == "gift_card":
                pm["balance"] = round(pm["balance"] + payment["amount"], 2)
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        order["payment_history"].extend(refunds)
        return order

    def _price_difference(self, order: dict, item_ids: list[str], new_item_ids: list[str]) -> float:
        all_ids = [i["item_id"] for i in order["items"]]
        for iid in item_ids:
            if item_ids.count(iid) > all_ids.count(iid):
                raise ToolError(f"{iid} not found")
        if len(item_ids) != len(new_item_ids):
            raise ToolError("The number of items to be exchanged should match")
        diff = 0.0
        for iid, new_iid in zip(item_ids, new_item_ids):
            item = next(i for i in order["items"] if i["item_id"] == iid)
            variant = self.get_variant(item["product_id"], new_iid)
            if not variant["available"]:
                raise ToolError(f"New item {new_iid} not found or available")
            diff += variant["price"] - item["price"]
        return round(diff, 2)

    def exchange_delivered_order_items(self, order_id: str, item_ids: list[str],
                                       new_item_ids: list[str], payment_method_id: str) -> dict:
        order = self.get_order(order_id)
        if order["status"] != "delivered":
            raise ToolError("Non-delivered order cannot be exchanged")
        diff = self._price_difference(order, item_ids, new_item_ids)
        pm = self.get_payment_method(order["user_id"], payment_method_id)
        if pm["source"] == "gift_card" and pm["balance"] < diff:
            raise ToolError("Insufficient gift card balance to pay for the price difference")
        order["status"] = "exchange requested"
        order["exchange_items"] = sorted(item_ids)
        order["exchange_new_items"] = sorted(new_item_ids)
        order["exchange_payment_method_id"] = payment_method_id
        order["exchange_price_difference"] = diff
        return order

    def modify_pending_order_address(self, order_id: str, address1: str, address2: str, city: str,
                                     state: str, country: str, zip: str) -> dict:
        order = self.get_order(order_id)
        if "pending" not in order["status"]:
            raise ToolError("Non-pending order cannot be modified")
        order["address"] = {"address1": address1, "address2": address2, "city": city,
                            "country": country, "state": state, "zip": zip}
        return order

    def modify_pending_order_items(self, order_id: str, item_ids: list[str],
                                   new_item_ids: list[str], payment_method_id: str) -> dict:
        order = self.get_order(order_id)
        if order["status"] != "pending":
            raise ToolError("Non-pending order cannot be modified")
        for iid, new_iid in zip(item_ids, new_item_ids):
            if iid == new_iid:
                raise ToolError("The new item id should be different from the old item id")
        diff = self._price_difference(order, item_ids, new_item_ids)
        pm = self.get_payment_method(order["user_id"], payment_method_id)
        if pm["source"] == "gift_card" and pm["balance"] < diff:
            raise ToolError("Insufficient gift card balance to pay for the new item")
        order["payment_history"].append({
            "transaction_type": "payment" if diff > 0 else "refund",
            "amount": abs(diff), "payment_method_id": payment_method_id})
        if pm["source"] == "gift_card":
            pm["balance"] = round(pm["balance"] - diff, 2)
        for iid, new_iid in zip(item_ids, new_item_ids):
            item = next(i for i in order["items"] if i["item_id"] == iid)
            variant = self.get_variant(item["product_id"], new_iid)
            item["item_id"] = new_iid
            item["price"] = variant["price"]
            item["options"] = variant["options"]
        order["status"] = "pending (item modified)"
        return order

    def modify_pending_order_payment(self, order_id: str, payment_method_id: str) -> dict:
        order = self.get_order(order_id)
        if "pending" not in order["status"]:
            raise ToolError("Non-pending order cannot be modified")
        pm = self.get_payment_method(order["user_id"], payment_method_id)
        history = order["payment_history"]
        if len(history) != 1 or history[0]["transaction_type"] != "payment":
            raise ToolError("There should be exactly one payment for a pending order")
        if history[0]["payment_method_id"] == payment_method_id:
            raise ToolError("The new payment method should be different from the current one")
        amount = history[0]["amount"]
        if pm["source"] == "gift_card" and pm["balance"] < amount:
            raise ToolError("Insufficient gift card balance to pay for the order")
        old_id = history[0]["payment_method_id"]
        history.extend([
            {"transaction_type": "payment", "amount": amount, "payment_method_id": payment_method_id},
            {"transaction_type": "refund", "amount": amount, "payment_method_id": old_id},
        ])
        if pm["source"] == "gift_card":
            pm["balance"] = round(pm["balance"] - amount, 2)
        old_pm = self.get_payment_method(order["user_id"], old_id)
        if old_pm["source"] == "gift_card":
            old_pm["balance"] = round(old_pm["balance"] + amount, 2)
        return order

    def modify_user_address(self, user_id: str, address1: str, address2: str, city: str,
                            state: str, country: str, zip: str) -> dict:
        user = self.get_user(user_id)
        user["address"] = {"address1": address1, "address2": address2, "city": city,
                           "country": country, "state": state, "zip": zip}
        return user

    def return_delivered_order_items(self, order_id: str, item_ids: list[str],
                                     payment_method_id: str) -> dict:
        order = self.get_order(order_id)
        if order["status"] != "delivered":
            raise ToolError("Non-delivered order cannot be returned")
        pm = self.get_payment_method(order["user_id"], payment_method_id)
        if pm["source"] != "gift_card" and payment_method_id != order["payment_history"][0]["payment_method_id"]:
            raise ToolError("Payment method should be the original payment method")
        all_ids = [i["item_id"] for i in order["items"]]
        for iid in item_ids:
            if item_ids.count(iid) > all_ids.count(iid):
                raise ToolError("Some item not found")
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = payment_method_id
        return order


def tool_result_to_text(result: Any) -> str:
    """Tool output as the compact text the model sees."""
    if isinstance(result, str):
        return result
    return json.dumps(result, separators=(",", ":"), ensure_ascii=False)
