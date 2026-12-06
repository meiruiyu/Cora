"""Descriptions of the actions Cora can take, in the JSON-schema style used for
function calling. Rendered into the system prompt for the model."""

from __future__ import annotations

import json

_ADDR = {
    "address1": {"type": "string", "description": "First line, e.g. '123 Main St'"},
    "address2": {"type": "string", "description": "Second line, e.g. 'Apt 1' or ''"},
    "city": {"type": "string"},
    "state": {"type": "string", "description": "e.g. 'CA'"},
    "country": {"type": "string", "description": "e.g. 'USA'"},
    "zip": {"type": "string", "description": "e.g. '12345'"},
}
_ORDER = {"order_id": {"type": "string", "description": "Order id such as '#W0000000' (keep the '#')"}}
_ITEMS = {
    "item_ids": {"type": "array", "items": {"type": "string"}, "description": "Item ids in the order to change"},
    "new_item_ids": {"type": "array", "items": {"type": "string"},
                     "description": "Replacement item ids, same position, same product"},
    "payment_method_id": {"type": "string", "description": "Pays or receives the price difference"},
}


def _tool(name: str, description: str, props: dict, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props,
                           "required": required if required is not None else list(props)},
        },
    }


TOOLS: list[dict] = [
    _tool("find_user_id_by_email", "Authenticate: find the user id from an email.",
          {"email": {"type": "string"}}),
    _tool("find_user_id_by_name_zip", "Authenticate: find the user id from first name, last name and zip code.",
          {"first_name": {"type": "string"}, "last_name": {"type": "string"}, "zip": {"type": "string"}}),
    _tool("get_user_details", "Get a user's profile, payment methods and order ids.",
          {"user_id": {"type": "string"}}),
    _tool("get_order_details", "Get the status, items and payments of an order.", _ORDER),
    _tool("get_product_details", "Get all variants (item ids, options, availability, price) of a product.",
          {"product_id": {"type": "string", "description": "Product id (different from item id)"}}),
    _tool("get_item_details", "Get one variant item by item id.", {"item_id": {"type": "string"}}),
    _tool("list_all_product_types", "List the 50 product names and their product ids.", {}),
    _tool("calculate", "Evaluate an arithmetic expression such as '2 + 2'.", {"expression": {"type": "string"}}),
    _tool("cancel_pending_order", "Cancel a pending order. Needs explicit user confirmation.",
          {**_ORDER, "reason": {"type": "string", "enum": ["no longer needed", "ordered by mistake"]}}),
    _tool("modify_pending_order_address", "Change the shipping address of a pending order. Needs confirmation.",
          {**_ORDER, **_ADDR}),
    _tool("modify_pending_order_items",
          "Swap items of a pending order for other options of the same product. Only once per order. Needs confirmation.",
          {**_ORDER, **_ITEMS}),
    _tool("modify_pending_order_payment", "Change the payment method of a pending order. Needs confirmation.",
          {**_ORDER, "payment_method_id": {"type": "string"}}),
    _tool("modify_user_address", "Change the user's default address. Needs confirmation.",
          {"user_id": {"type": "string"}, **_ADDR}),
    _tool("return_delivered_order_items",
          "Return items of a delivered order; refund to the original payment method or a gift card. Needs confirmation.",
          {**_ORDER, "item_ids": _ITEMS["item_ids"], "payment_method_id": {"type": "string"}}),
    _tool("exchange_delivered_order_items",
          "Exchange items of a delivered order for other options of the same product. Only once per order. Needs confirmation.",
          {**_ORDER, **_ITEMS}),
    _tool("transfer_to_human_agents", "Transfer to a human agent with a summary of the issue.",
          {"summary": {"type": "string"}}),
]

TOOL_NAMES = [t["function"]["name"] for t in TOOLS]


def tools_json() -> str:
    """One compact JSON line per tool, the format Qwen-style models were trained on."""
    return "\n".join(json.dumps(t, separators=(",", ":")) for t in TOOLS)
