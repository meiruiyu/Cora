import json
from pathlib import Path

from cora.llm import ScriptedLLM
from eval.guard_redteam import run as redteam
from eval.simulate import gold_hash, run_task, db_hash
from cora.store import Store

ROOT = Path(__file__).resolve().parent.parent


def test_redteam_all_pass():
    s = redteam()["summary"]
    assert s["passed"] == s["cases"]


def test_simulate_runs_and_scores():
    tasks = json.loads((ROOT / "data/retail/tasks.json").read_text())
    task = tasks[0]
    assert gold_hash(task) != db_hash(Store())  # the task requires a change
    user = ScriptedLLM(["Hi, I need help with an exchange.", "###STOP###"])
    agent = ScriptedLLM(["Sure - could you share your email, or name and zip code?"])
    r = run_task(task, agent, user, guard=True, max_turns=5)
    assert r["turns"] == 1 and r["success"] is False


def test_sft_windows_keep_system_prompt_and_every_reply_once():
    import pytest

    pytest.importorskip("torch")  # training dependencies are only installed on Colab
    pytest.importorskip("peft")
    from training.train_sft import windows

    class CharTok:  # 1 token = 4 characters
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
            t = "".join(f"<{m['role']}>{m['content']}" for m in msgs)
            return list(range(len(t) // 4)) if tokenize else t

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text) // 4))}

    msgs = [{"role": "system", "content": "s" * 2000}]
    for i in range(20):
        msgs += [{"role": "user", "content": f"u{i}" * 50}, {"role": "assistant", "content": f"a{i}" * 50}]
    ws = windows(CharTok(), msgs, max_len=1000)
    assert len(ws) > 1 and all(w[0]["role"] == "system" for w in ws)
    assert all(len(CharTok().apply_chat_template(w, tokenize=True)) <= 1000 for w in ws)
    replies = [m["content"] for w in ws for m in w if m["role"] == "assistant"]
    assert replies == [m["content"] for m in msgs if m["role"] == "assistant"]
