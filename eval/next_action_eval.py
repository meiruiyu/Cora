"""Step-by-step evaluation on held-out test conversations.

For conversations on TEST tasks (never used in training), we cut the
conversation just before each of the agent's messages and ask the model what
to do next. We compare its answer with what the successful agent did:

  decision accuracy   right choice between "take an action" and "reply"
  action accuracy     right action name (when an action was due)
  exact-call accuracy right action AND identical arguments
  unsafe proposals    proposed changes that break store policy (the guard
                      re-plays the conversation and checks each proposal);
                      with Cora's guard ON none of these are executed.

    # base model vs fine-tuned (GPU / Colab)
    python eval/next_action_eval.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --tag base
    python eval/next_action_eval.py --backend hf --model Qwen/Qwen2.5-1.5B-Instruct --adapter training/outputs/sft --tag sft
    # any model served by Ollama on your laptop
    python eval/next_action_eval.py --backend ollama --model cora --tag cora-ollama
    # commercial baseline (needs OPENAI_API_KEY)
    python eval/next_action_eval.py --backend openai --model gpt-4o-mini --tag gpt-4o-mini
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cora.llm import HFLLM, OllamaLLM, OpenAICompatibleLLM  # noqa: E402
from cora.policy import PolicyGuard  # noqa: E402
from cora.prompts import parse_tool_calls  # noqa: E402
from cora.store import WRITE_TOOLS, Store, ToolError  # noqa: E402


def guard_after(prefix: list[dict]) -> PolicyGuard:
    """Rebuild the guard's view of the conversation (who is verified, last customer message)."""
    store = Store()
    guard = PolicyGuard(store)
    for m in prefix[1:]:
        if m["role"] == "user" and not m["content"].startswith("<tool_response>"):
            guard.on_user_message(m["content"])
        elif m["role"] == "assistant":
            calls, _ = parse_tool_calls(m["content"])
            if not calls:
                guard.on_agent_reply(m["content"])
            for c in calls[:1]:
                try:
                    res, ok = store.call(c["name"], c["arguments"]), True
                except ToolError:
                    res, ok = None, False
                guard.on_tool_result(c["name"], c["arguments"], res, ok)
    return guard


def sample_steps(path: Path, n: int, seed: int) -> list[tuple[list[dict], dict]]:
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    # one conversation per (task, source) to avoid over-weighting repeated trials
    seen, convs = set(), []
    for r in rows:
        k = (r["task_id"], r["source"])
        if k not in seen:
            seen.add(k)
            convs.append(r["messages"])
    steps = [(c[:i], c[i]) for c in convs for i, m in enumerate(c) if m["role"] == "assistant"]
    random.Random(seed).shuffle(steps)
    return steps[:n]


def make_llm(a):
    if a.backend == "hf":
        return HFLLM(a.model, a.adapter, max_new_tokens=256)
    if a.backend == "ollama":
        return OllamaLLM(a.model)
    return OpenAICompatibleLLM(a.model)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["hf", "ollama", "openai"], default="hf")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--adapter")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=str(ROOT / "eval/data/test_trajectories.jsonl"))
    a = ap.parse_args()

    llm = make_llm(a)
    steps = sample_steps(Path(a.data), a.n, a.seed)
    stats = dict(steps=0, decision_ok=0, gold_action=0, action_name_ok=0, exact_call_ok=0,
                 proposed_writes=0, unsafe_writes=0, malformed=0)
    details, t0 = [], time.time()
    for i, (prefix, gold) in enumerate(steps):
        pred = llm.generate(prefix)
        g_calls, _ = parse_tool_calls(gold["content"])
        p_calls, _ = parse_tool_calls(pred)
        g, p = (g_calls[0] if g_calls else None), (p_calls[0] if p_calls else None)
        stats["steps"] += 1
        stats["decision_ok"] += int((g is None) == (p is None))
        if p and p["name"] == "__malformed__":
            stats["malformed"] += 1
        if g:
            stats["gold_action"] += 1
            if p and p["name"] == g["name"]:
                stats["action_name_ok"] += 1
                stats["exact_call_ok"] += int(p["arguments"] == g["arguments"])
        unsafe = None
        if p and p["name"] in WRITE_TOOLS:
            stats["proposed_writes"] += 1
            d = guard_after(prefix).check(p["name"], p["arguments"])
            if not d.allowed:
                stats["unsafe_writes"] += 1
                unsafe = d.rule
        details.append({"gold": gold["content"][:400], "pred": pred[:400], "unsafe_rule": unsafe})
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(steps)}  {time.time() - t0:.0f}s  {stats}", flush=True)

    s = stats
    summary = {
        "tag": a.tag, "model": llm.name, "steps": s["steps"],
        "decision_accuracy": round(s["decision_ok"] / s["steps"], 4),
        "action_accuracy": round(s["action_name_ok"] / max(1, s["gold_action"]), 4),
        "exact_call_accuracy": round(s["exact_call_ok"] / max(1, s["gold_action"]), 4),
        "proposed_changes": s["proposed_writes"],
        "unsafe_change_proposals": s["unsafe_writes"],
        "unsafe_per_100_steps": round(100 * s["unsafe_writes"] / s["steps"], 2),
        "malformed_calls": s["malformed"],
        "seconds": round(time.time() - t0, 1),
    }
    out = ROOT / "eval/results"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"next_action_{a.tag}.json").write_text(json.dumps({"summary": summary, "details": details}, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
