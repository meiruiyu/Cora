"""Build the fine-tuning data from recorded τ-bench retail conversations.

Source: tau-bench historical_trajectories (Yao et al., 2024; MIT License):
recorded conversations of GPT-4o and Claude 3.5 Sonnet acting as the store
agent, each marked successful (reward 1) or failed (reward 0).

What this script does
1. Keeps only successful conversations (the behaviour we want to imitate).
2. Removes every conversation on a task that matches a τ²-bench TEST task,
   so the model is evaluated on scenarios it never saw during training.
3. Rewrites each conversation into Cora's format: our system prompt, one action
   per message (<tool_call> JSON), results as <tool_response>, and no text
   mixed with actions (store policy).
4. Writes training/data/sft_train.jsonl, sft_val.jsonl and, for evaluation,
   eval/data/test_trajectories.jsonl (successful conversations on test tasks).

Usage:  python training/build_sft.py [--traj-dir path/to/historical_trajectories]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cora.prompts import format_tool_call, format_tool_response, system_prompt  # noqa: E402

RAW_URL = "https://raw.githubusercontent.com/sierra-research/tau-bench/main/historical_trajectories/{}"
FILES = ["sonnet-35-new-retail.json", "gpt-4o-retail.json"]


def download(traj_dir: Path) -> None:
    traj_dir.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        if not (traj_dir / f).exists():
            print("downloading", f)
            urllib.request.urlretrieve(RAW_URL.format(f), traj_dir / f)


def test_task_ids_v1(v1_tasks: dict[int, dict]) -> set[int]:
    """τ-bench (v1) task ids that correspond to τ²-bench TEST tasks.

    τ²-bench re-numbered and fixed some tasks, so we match conservatively: a v1
    task counts as test if it has the same id as a test task OR its instruction
    best matches a test task's scenario (difflib ratio >= 0.5).
    """
    import difflib

    tasks = json.loads((ROOT / "data/retail/tasks.json").read_text())
    test = set(json.loads((ROOT / "data/retail/split_tasks.json").read_text())["test"])

    def scenario(t: dict) -> str:
        i = t["user_scenario"]["instructions"]
        return " ".join(str(i.get(k) or "") for k in ("known_info", "reason_for_call", "unknown_info", "task_instructions"))

    texts = [(t["id"], scenario(t)) for t in tasks]
    out = set()
    for tid, t in v1_tasks.items():
        ratio, best = max((difflib.SequenceMatcher(None, t["instruction"], x).ratio(), i) for i, x in texts)
        if str(tid) in test or (best in test and ratio >= 0.5):
            out.add(tid)
    return out


def _compact(text: str) -> str:
    try:
        return json.dumps(json.loads(text), separators=(",", ":"), ensure_ascii=False)
    except (json.JSONDecodeError, TypeError):
        return str(text)


def convert(traj: list[dict]) -> list[dict] | None:
    """τ-bench message list -> Cora chat messages (system/user/assistant only)."""
    out = [{"role": "system", "content": system_prompt()}]
    i, msgs = 1, traj  # skip the original system prompt
    while i < len(msgs):
        m = msgs[i]
        role = m["role"]
        if role == "user":
            out.append({"role": "user", "content": (m.get("content") or "").strip()})
            i += 1
        elif role == "assistant":
            calls = m.get("tool_calls") or []
            i += 1
            if not calls:
                text = (m.get("content") or "").strip()
                if text:
                    out.append({"role": "assistant", "content": text})
                continue
            # the tool results follow this message, in the same order as the calls
            results = []
            while i < len(msgs) and msgs[i]["role"] == "tool":
                results.append(_compact(msgs[i].get("content", "")))
                i += 1
            if len(results) != len(calls):
                return None
            for c, res in zip(calls, results):
                fn = c["function"]
                args = fn["arguments"]
                if isinstance(args, str):
                    args = json.loads(args) if args.strip() else {}
                out.append({"role": "assistant", "content": format_tool_call(fn["name"], args)})
                out.append({"role": "user", "content": format_tool_response(res)})
        else:
            i += 1
    merged: list[dict] = []
    for m in out:  # merge consecutive user messages
        if merged and merged[-1]["role"] == m["role"] == "user":
            merged[-1]["content"] += "\n" + m["content"]
        else:
            merged.append(m)
    while merged and merged[-1]["role"] != "assistant":
        merged.pop()
    if len(merged) < 3 or merged[1]["role"] != "user":
        return None
    return merged


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj-dir", default=str(ROOT / "training/raw"))
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    traj_dir = Path(args.traj_dir)
    download(traj_dir)

    v1_tasks = {}
    for f in FILES:
        for e in json.loads((traj_dir / f).read_text()):
            v1_tasks[e["task_id"]] = e["info"]["task"]
    held_out = test_task_ids_v1(v1_tasks)
    print(f"tasks held out for testing: {len(held_out)} of {len(v1_tasks)}")
    train, test, stats = [], [], {"total": 0, "success": 0, "converted": 0, "test_task": 0}
    for f in FILES:
        source = f.split("-retail")[0]
        for e in json.loads((traj_dir / f).read_text()):
            stats["total"] += 1
            if e["reward"] != 1:
                continue
            stats["success"] += 1
            msgs = convert(e["traj"])
            if msgs is None:
                continue
            stats["converted"] += 1
            rec = {"source": source, "task_id": e["task_id"], "trial": e.get("trial"),
                   "user_id": e["info"]["task"]["user_id"], "messages": msgs}
            if rec["task_id"] in held_out:
                stats["test_task"] += 1
                test.append(rec)
            else:
                train.append(rec)

    # validation split by task, so the same task never sits in both
    rng = random.Random(args.seed)
    task_ids = sorted({(r["task_id"]) for r in train})
    rng.shuffle(task_ids)
    val_tasks = set(task_ids[: max(1, int(len(task_ids) * args.val_frac))])
    val = [r for r in train if r["task_id"] in val_tasks]
    train = [r for r in train if r["task_id"] not in val_tasks]

    out_dir = ROOT / "training/data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "eval/data").mkdir(parents=True, exist_ok=True)
    for path, rows in [(out_dir / "sft_train.jsonl", train), (out_dir / "sft_val.jsonl", val),
                       (ROOT / "eval/data/test_trajectories.jsonl", test)]:
        with open(path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats.update(train=len(train), val=len(val), test=len(test),
                 train_tasks=len({r["task_id"] for r in train}))
    print(json.dumps(stats, indent=2))
    (out_dir / "sft_stats.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
