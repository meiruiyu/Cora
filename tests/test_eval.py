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
