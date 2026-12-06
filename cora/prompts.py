"""System prompt and the text format for actions.

We use the function-calling format native to Qwen2.5 models (a JSON object in
<tool_call> tags; results come back in <tool_response> tags). The same format
is used for fine-tuning and at serving time, and it is plain text, so any
chat model (local or commercial) can run behind Cora.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .store import load_policy
from .tools_schema import tools_json

INTRO = (
    "You are Cora, a customer service agent for an online store. You talk with one customer, "
    "and you can look up and change their orders using the tools below. Follow the store policy exactly. "
    "Be brief, friendly and precise."
)

TOOL_INSTRUCTIONS = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>

Make at most one function call per message. A message is either one function call or a reply to the customer, never both.
Always get facts (user ids, orders, items, prices) from a function call. Never invent them.

# Example of the format (a made-up customer, not real data)
Customer: Hi, please cancel my order #W1111111. My email is jane.doe9@example.com
You: <tool_call>
{"name": "find_user_id_by_email", "arguments": {"email": "jane.doe9@example.com"}}
</tool_call>
Customer: <tool_response>
jane_doe_1234
</tool_response>
You: <tool_call>
{"name": "get_order_details", "arguments": {"order_id": "#W1111111"}}
</tool_call>
Customer: <tool_response>
{"order_id": "#W1111111", "user_id": "jane_doe_1234", "status": "pending", "items": [{"name": "Lamp", "price": 50.0}], "payment_history": [{"amount": 50.0, "payment_method_id": "paypal_1"}]}
</tool_response>
You: Thanks, Jane. Order #W1111111 (Lamp, $50.00) is pending. Why would you like to cancel it: "no longer needed" or "ordered by mistake"?
Customer: no longer needed
You: To confirm: cancel order #W1111111 because it is no longer needed, with $50.00 refunded to PayPal in 5-7 business days. Shall I proceed (yes/no)?
Customer: yes
You: <tool_call>
{"name": "cancel_pending_order", "arguments": {"order_id": "#W1111111", "reason": "no longer needed"}}
</tool_call>"""


def system_prompt() -> str:
    tools = TOOL_INSTRUCTIONS.replace("{tools}", tools_json())
    return f"{INTRO}\n\n{load_policy().strip()}\n\n{tools}"


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def format_tool_response(text: str) -> str:
    return f"<tool_response>\n{text}\n</tool_response>"


_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.S)


def _loads_lenient(blob: str) -> Any:
    blob = blob.strip().strip("`")
    if blob.startswith("json"):
        blob = blob[4:]
    try:
        return json.loads(blob)
    except json.JSONDecodeError:
        # take the outermost {...}
        start, end = blob.find("{"), blob.rfind("}")
        if start != -1 and end > start:
            return json.loads(blob[start:end + 1])
        raise


_BARE_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```|^\s*(\{.*\})\s*$", re.S)


def _bare_call(text: str) -> dict[str, Any] | None:
    """Small models sometimes write the call as bare JSON, without the tags."""
    from .tools_schema import TOOL_NAMES

    m = _BARE_JSON_RE.search(text or "")
    if not m:
        return None
    try:
        obj = _loads_lenient(m.group(1) or m.group(2))
    except (json.JSONDecodeError, ValueError):
        return None
    if isinstance(obj, dict) and obj.get("name") in TOOL_NAMES:
        args = obj.get("arguments") or obj.get("parameters") or {}
        return {"name": obj["name"], "arguments": args if isinstance(args, dict) else {}}
    return None


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Return (tool calls, remaining text). Each call is {'name', 'arguments'}."""
    if "<tool_call>" not in (text or ""):
        bare = _bare_call(text)
        if bare:
            return [bare], ""
    calls: list[dict[str, Any]] = []
    for m in _CALL_RE.finditer(text or ""):
        try:
            obj = _loads_lenient(m.group(1))
        except (json.JSONDecodeError, ValueError):
            calls.append({"name": "__malformed__", "arguments": {"raw": m.group(1)[:500]}})
            continue
        if isinstance(obj, dict) and "name" in obj:
            args = obj.get("arguments") or obj.get("parameters") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": str(obj["name"]), "arguments": args if isinstance(args, dict) else {}})
    remaining = _CALL_RE.sub("", text or "").strip()
    return calls, remaining
