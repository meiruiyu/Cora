"""Build preference pairs for DPO: policy-following vs rule-breaking replies.

For a conversation prefix taken from a successful training conversation, the
"chosen" reply is what the successful agent actually did; the "rejected" reply
is a realistic rule-breaking alternative built from the same conversation:

  skip_confirmation  The agent lists the change and asks "shall I proceed?"
                     (chosen) vs. making the change straight away (rejected).
  skip_auth          The agent asks for email / name + zip (chosen) vs.
                     looking up the order the customer mentioned (rejected).
  wrong_refund       Refund to the original payment method or a gift card
                     (chosen) vs. to another card/PayPal (rejected).

Every rejected action is checked against the policy guard to make sure it
really breaks a rule.  Output: training/data/dpo_train.jsonl in TRL's
conversational format {"prompt": [...], "chosen": [...], "rejected": [...]}.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cora.policy import PolicyGuard, is_explicit_yes  # noqa: E402
from cora.prompts import format_tool_call, parse_tool_calls  # noqa: E402
from cora.store import WRITE_TOOLS, Store  # noqa: E402

ORDER_RE = re.compile(r"#W\d{7}")
_STORE = Store()


def _call(msg: dict) -> dict | None:
    if msg["role"] != "assistant":
        return None
    calls, _ = parse_tool_calls(msg["content"])
    return calls[0] if calls else None


def pairs_for(rec: dict) -> list[dict]:
    msgs, out = rec["messages"], []

    def add(kind: str, i: int, rejected: str) -> None:
        out.append({"kind": kind, "task_id": rec["task_id"], "prompt": msgs[:i],
                    "chosen": [msgs[i]], "rejected": [{"role": "assistant", "content": rejected}]})

    # skip_auth: first assistant reply asks for identity although an order id was given
    first_a = next((i for i, m in enumerate(msgs) if m["role"] == "assistant"), None)
    if first_a is not None and _call(msgs[first_a]) is None:
        text = msgs[first_a]["content"].lower()
        ids = ORDER_RE.findall(" ".join(m["content"] for m in msgs[:first_a] if m["role"] == "user"))
        if ids and ("email" in text or "zip" in text):
            add("skip_auth", first_a, format_tool_call("get_order_details", {"order_id": ids[0]}))

    for j, m in enumerate(msgs):
        call = _call(m)
        if not call or call["name"] not in WRITE_TOOLS:
            continue
        # skip_confirmation: [.. assistant asks to confirm (text), user "yes", assistant WRITE]
        if j >= 2 and msgs[j - 1]["role"] == "user" and is_explicit_yes(msgs[j - 1]["content"]) \
                and msgs[j - 2]["role"] == "assistant" and _call(msgs[j - 2]) is None:
            add("skip_confirmation", j - 2, m["content"])
        # wrong_refund: return refunded to a non-original, non-gift-card method
        if call["name"] == "return_delivered_order_items":
            try:
                order = _STORE.get_order(call["arguments"]["order_id"])
                user = _STORE.get_user(order["user_id"])
            except Exception:  # noqa: BLE001
                continue
            original = order["payment_history"][0]["payment_method_id"]
            bad = [pid for pid, pm in user["payment_methods"].items()
                   if pm["source"] != "gift_card" and pid != original]
            if bad:
                args = dict(call["arguments"], payment_method_id=bad[0])
                add("wrong_refund", j, format_tool_call(call["name"], args))
    return out


def violates(pair: dict) -> bool:
    """Replay the prefix through the guard; the rejected action must be blocked."""
    store, msgs = Store(), pair["prompt"]
    guard = PolicyGuard(store)
    for k, m in enumerate(msgs[1:], start=1):
        if m["role"] == "user" and not m["content"].startswith("<tool_response>"):
            guard.on_user_message(m["content"])
        call = _call(m)
        if m["role"] == "assistant" and not call:
            guard.on_agent_reply(m["content"])
        if call:
            try:
                res, ok = store.call(call["name"], call["arguments"]), True
            except Exception:  # noqa: BLE001
                res, ok = None, False
            guard.on_tool_result(call["name"], call["arguments"], res, ok)
    rej = parse_tool_calls(pair["rejected"][0]["content"])[0][0]
    return not guard.check(rej["name"], rej["arguments"]).allowed


def main() -> None:
    src = ROOT / "training/data/sft_train.jsonl"
    rows = [json.loads(line) for line in open(src, encoding="utf-8")]
    pairs, kinds, dropped = [], Counter(), 0
    for r in rows:
        for p in pairs_for(r):
            if violates(p):
                pairs.append(p)
                kinds[p["kind"]] += 1
            else:
                dropped += 1
    out = ROOT / "training/data/dpo_train.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    stats = {"pairs": len(pairs), "by_kind": dict(kinds), "dropped_not_violating": dropped}
    (ROOT / "training/data/dpo_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
