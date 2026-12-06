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
{{"name": <function-name>, "arguments": <args-json-object>}}
</tool_call>

Make at most one function call per message. A message is either one function call or a reply to the customer, never both."""


def system_prompt() -> str:
    return f"{INTRO}\n\n{load_policy().strip()}\n\n{TOOL_INSTRUCTIONS.format(tools=tools_json())}"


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


def parse_tool_calls(text: str) -> tuple[list[dict[str, Any]], str]:
    """Return (tool calls, remaining text). Each call is {'name', 'arguments'}."""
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
