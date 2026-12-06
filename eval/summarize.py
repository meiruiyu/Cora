"""Print all evaluation results in eval/results/ as Markdown tables."""

from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def load(name: str):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    a = load("commercial_audit.json")
    if a:
        print("## Commercial agents replayed through the policy guard (τ-bench retail, all recorded conversations)\n")
        print("| Model | Conversations | Task success | Conv. with policy-breaking change | ...that the order system let through | Conv. with a wrong change |")
        print("|---|---|---|---|---|---|")
        for m, r in a["report"].items():
            print(f"| {m} | {r['conversations']} | {pct(r['task_success_rate'])} | {pct(r['policy_break_rate'])} | "
                  f"{pct(r['unprotected_policy_break_rate'])} | {pct(r['wrong_change_rate'])} |")
        print()
    g = load("guard_redteam.json")
    if g:
        s = g["summary"]
        print(f"## Guard red-team: blocked {s['blocked']}/{s['rule_breaking_requests']} rule-breaking requests, "
              f"allowed {s['allowed']}/{s['legitimate_requests']} legitimate ones\n")
    rows = [json.loads(p.read_text())["summary"] for p in sorted(RES.glob("next_action_*.json"))]
    if rows:
        print("## Next-step accuracy on held-out test conversations\n")
        print("| Model | Steps | Act-vs-reply decision | Right action | Exact call | Unsafe change proposals /100 steps |")
        print("|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['tag']} | {r['steps']} | {pct(r['decision_accuracy'])} | {pct(r['action_accuracy'])} | "
                  f"{pct(r['exact_call_accuracy'])} | {r['unsafe_per_100_steps']} |")
        print()
    rows = [json.loads(p.read_text())["summary"] for p in sorted(RES.glob("simulate_*.json"))]
    if rows:
        print("## End-to-end on τ²-bench test scenarios\n")
        print("| Run | Guard | Tasks | Completed correctly | Tasks with executed policy break | Blocked attempts | s/task |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['tag']} | {'on' if r['guard'] else 'off'} | {r['tasks']} | {pct(r['task_success_rate'])} | "
                  f"{pct(r['policy_break_rate'])} | {r['policy_breaks_blocked']} | {r['avg_seconds_per_task']} |")
    b = load("abcd_request_mix.json")
    if b:
        print(f"\n## ABCD: {pct(b['share_needing_account_or_order_action'])} of {b['conversations']:,} support chats "
              "are about an order, shipment, refund, subscription or account change.")


if __name__ == "__main__":
    main()
