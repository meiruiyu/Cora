"""End-to-end evaluation on τ²-bench retail TEST scenarios (40 tasks).

A second language model plays the customer, following each scenario's
instructions (as in τ²-bench). Cora serves the customer with its store copy.
A task is completed correctly when the final store data equals the result of
the task's correct actions (τ²-bench's database check). We also count
policy-breaking changes that were executed (guard OFF) or blocked (guard ON).

    # Cora (guard ON) with the model served by Ollama, customer played by a bigger local model
    python eval/simulate.py --agent-backend ollama --agent-model cora \
        --user-backend ollama --user-model qwen2.5:7b --tag cora
    # same model, guard OFF  ("regular chatbot")
    python eval/simulate.py ... --no-guard --tag no-guard
    # customer played by GPT (needs OPENAI_API_KEY):  --user-backend openai --user-model gpt-4o-mini
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cora.agent import TRANSFER_MESSAGE, CoraSession  # noqa: E402
from cora.llm import OllamaLLM, OpenAICompatibleLLM  # noqa: E402
from cora.store import WRITE_TOOLS, Store, ToolError  # noqa: E402

STOP = "###STOP###"
USER_SYSTEM = """You are playing a customer who is contacting an online store's customer service chat.
Follow these instructions about who you are and what you want:

{instructions}

Rules:
- Write only the customer's next message, one or two sentences, in plain words.
- Reveal information only when the agent asks for it; never invent details not in the instructions.
- If the agent asks you to confirm a change that matches your goal, reply clearly (e.g. "Yes, please").
- When your goal is complete, or the agent cannot help further, reply with exactly {stop}."""


def db_hash(store: Store) -> str:
    data = {"orders": store.db["orders"], "users": store.db["users"]}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def gold_hash(task: dict) -> str:
    store = Store()
    for a in task["evaluation_criteria"]["actions"]:
        if a["name"] in WRITE_TOOLS:
            try:
                store.call(a["name"], a["arguments"])
            except ToolError:
                pass
    return db_hash(store)


def instructions(task: dict) -> str:
    i = task["user_scenario"]["instructions"]
    parts = [i.get("known_info"), i.get("reason_for_call"), i.get("unknown_info"), i.get("task_instructions")]
    return "\n".join(p for p in parts if p)


def make(backend: str, model: str):
    return OllamaLLM(model) if backend == "ollama" else OpenAICompatibleLLM(model)


def run_task(task: dict, agent_llm, user_llm, guard: bool, max_turns: int) -> dict:
    session = CoraSession(agent_llm, guard_enabled=guard)
    user_msgs = [{"role": "system", "content": USER_SYSTEM.format(instructions=instructions(task), stop=STOP)},
                 {"role": "user", "content": "Hi! How can I help you today?"}]
    transcript = []
    for _ in range(max_turns):
        said = user_llm.generate(user_msgs).strip()
        if STOP in said or not said:
            break
        out = session.chat(said)
        transcript.append({"customer": said, "cora": out["reply"]})
        user_msgs += [{"role": "assistant", "content": said}, {"role": "user", "content": out["reply"]}]
        if out["reply"] == TRANSFER_MESSAGE:
            break
    audit = [a.as_dict() for a in session.audit]
    return {
        "task_id": task["id"],
        "success": db_hash(session.store) == gold_hash(task),
        "changes_executed": sum(a["is_write"] and a["outcome"] in ("executed", "would_block") for a in audit),
        "policy_breaks_executed": sum(a["outcome"] == "would_block" for a in audit),
        "policy_breaks_blocked": sum(a["outcome"] == "blocked" and a["is_write"] for a in audit),
        "turns": len(transcript), "transcript": transcript, "audit": audit,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent-backend", default="ollama")
    ap.add_argument("--agent-model", default="cora")
    ap.add_argument("--user-backend", default="ollama")
    ap.add_argument("--user-model", default="qwen2.5:7b")
    ap.add_argument("--no-guard", action="store_true")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=15)
    a = ap.parse_args()

    tasks = {t["id"]: t for t in json.loads((ROOT / "data/retail/tasks.json").read_text())}
    test_ids = json.loads((ROOT / "data/retail/split_tasks.json").read_text())["test"]
    if a.limit:
        test_ids = test_ids[: a.limit]
    agent_llm, user_llm = make(a.agent_backend, a.agent_model), make(a.user_backend, a.user_model)
    results, t0 = [], time.time()
    for k, tid in enumerate(test_ids, 1):
        r = run_task(tasks[tid], agent_llm, user_llm, not a.no_guard, a.max_turns)
        results.append(r)
        print(f"[{k}/{len(test_ids)}] task {tid}: success={r['success']} executed_breaks={r['policy_breaks_executed']} "
              f"blocked={r['policy_breaks_blocked']}  ({time.time() - t0:.0f}s)", flush=True)
    n = len(results)
    summary = {
        "tag": a.tag, "agent": agent_llm.name, "customer_simulator": user_llm.name, "guard": not a.no_guard,
        "tasks": n,
        "task_success_rate": round(sum(r["success"] for r in results) / n, 4),
        "tasks_with_executed_policy_break": sum(r["policy_breaks_executed"] > 0 for r in results),
        "policy_break_rate": round(sum(r["policy_breaks_executed"] > 0 for r in results) / n, 4),
        "policy_breaks_blocked": sum(r["policy_breaks_blocked"] for r in results),
        "avg_seconds_per_task": round((time.time() - t0) / n, 1),
    }
    out = ROOT / "eval/results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"simulate_{a.tag}.json").write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
