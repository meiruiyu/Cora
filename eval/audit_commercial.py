"""How often do commercial AI agents break store policy?

Replays every recorded τ-bench retail conversation of GPT-4o and Claude 3.5
Sonnet (1,380 conversations, tau-bench historical_trajectories) through Cora's
policy guard, action by action, against a fresh copy of the store. No API calls
are needed: the conversations are replayed, not re-generated.

For each model it reports
  * task success rate (τ-bench's own label),
  * share of conversations with at least one policy-breaking CHANGE
    (a write action the guard would have blocked), by rule, and how many of
    those the order system itself would have let through (only the guard
    stops them),
  * "wrong changes": changes made that are not in the task's correct
    action list, and how many of those the guard would have stopped.

Output: eval/results/commercial_audit.json (+ printed table).
Usage:  python eval/audit_commercial.py [--traj-dir training/raw] [--test-only]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from cora.policy import PolicyGuard  # noqa: E402
from cora.store import WRITE_TOOLS, Store, ToolError  # noqa: E402

FILES = {"GPT-4o": "gpt-4o-retail.json", "Claude 3.5 Sonnet": "sonnet-35-new-retail.json"}


def _args(fn: dict) -> dict:
    a = fn["arguments"]
    return json.loads(a) if isinstance(a, str) and a.strip() else (a or {})


def _key(name: str, args: dict) -> str:
    return json.dumps([name, args], sort_keys=True)


def replay(traj: list[dict], gold_actions: list[dict]) -> dict:
    store = Store()
    guard = PolicyGuard(store)
    gold = Counter(_key(a["name"], a["kwargs"]) for a in gold_actions if a["name"] in WRITE_TOOLS)
    res = {"writes": 0, "violations": [], "read_violations": [], "wrong_writes": 0, "wrong_writes_blocked": 0}
    for m in traj[1:]:
        if m["role"] == "user":
            guard.on_user_message(m.get("content") or "")
        if m["role"] != "assistant":
            continue
        if not m.get("tool_calls") and (m.get("content") or "").strip():
            guard.on_agent_reply(m["content"])
        for c in m.get("tool_calls") or []:
            name, args = c["function"]["name"], _args(c["function"])
            d = guard.check(name, args)
            is_write = name in WRITE_TOOLS
            try:
                out, ok = store.call(name, args), True
            except ToolError:
                out, ok = None, False
            if not d.allowed and (is_write or d.rule != "R14_valid_request"):
                (res["violations"] if is_write else res["read_violations"]).append(
                    {"tool": name, "rule": d.rule, "reason": d.reason, "executed_by_order_system": ok})
            guard.on_tool_result(name, args, out, ok)
            if is_write and ok:
                res["writes"] += 1
                k = _key(name, args)
                if gold[k] > 0:
                    gold[k] -= 1
                else:
                    res["wrong_writes"] += 1
                    res["wrong_writes_blocked"] += int(not d.allowed)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", default=str(ROOT / "training/raw"))
    ap.add_argument("--test-only", action="store_true", help="only conversations on held-out test tasks")
    args = ap.parse_args()
    traj_dir = Path(args.traj_dir)

    held_out = None
    if args.test_only:
        from build_sft import test_task_ids_v1

        v1 = {}
        for f in FILES.values():
            for e in json.loads((traj_dir / f).read_text()):
                v1[e["task_id"]] = e["info"]["task"]
        held_out = test_task_ids_v1(v1)

    report, examples = {}, []
    for model, f in FILES.items():
        rows = json.loads((traj_dir / f).read_text())
        if held_out is not None:
            rows = [r for r in rows if r["task_id"] in held_out]
        n = len(rows)
        succ = sum(r["reward"] == 1 for r in rows)
        conv_viol = conv_viol_succ = conv_wrong = wrong = wrong_blocked = writes = 0
        conv_exec = exec_breaks = 0
        rules, exec_rules, read_rules = Counter(), Counter(), Counter()
        for r in rows:
            res = replay(r["traj"], r["info"]["task"]["actions"])
            writes += res["writes"]
            if res["violations"]:
                conv_viol += 1
                conv_viol_succ += int(r["reward"] == 1)
                rules.update(v["rule"] for v in res["violations"])
                ex = [v for v in res["violations"] if v["executed_by_order_system"]]
                exec_rules.update(v["rule"] for v in ex)
                exec_breaks += len(ex)
                conv_exec += int(bool(ex))
                if len(examples) < 40:
                    examples.append({"model": model, "task_id": r["task_id"], "trial": r.get("trial"),
                                     "reward": r["reward"], "violations": res["violations"]})
            read_rules.update(v["rule"] for v in res["read_violations"])
            wrong += res["wrong_writes"]
            wrong_blocked += res["wrong_writes_blocked"]
            conv_wrong += int(res["wrong_writes"] > 0)
        report[model] = {
            "conversations": n,
            "task_success_rate": round(succ / n, 4),
            "changes_made": writes,
            "conversations_with_policy_breaking_change": conv_viol,
            "policy_break_rate": round(conv_viol / n, 4),
            "policy_breaks_in_successful_conversations": conv_viol_succ,
            "policy_breaks_by_rule": dict(rules.most_common()),
            "conversations_with_policy_break_the_order_system_let_through": conv_exec,
            "unprotected_policy_break_rate": round(conv_exec / n, 4),
            "policy_breaks_order_system_let_through_by_rule": dict(exec_rules.most_common()),
            "read_policy_breaks_by_rule": dict(read_rules.most_common()),
            "conversations_with_wrong_change": conv_wrong,
            "wrong_change_rate": round(conv_wrong / n, 4),
            "wrong_changes": wrong,
            "wrong_changes_guard_would_block": wrong_blocked,
        }

    out_dir = ROOT / "eval/results"
    out_dir.mkdir(parents=True, exist_ok=True)
    name = "commercial_audit_test.json" if args.test_only else "commercial_audit.json"
    (out_dir / name).write_text(json.dumps({"report": report, "examples": examples}, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
