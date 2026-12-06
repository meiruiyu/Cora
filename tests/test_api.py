from fastapi.testclient import TestClient

from api import main
from cora.llm import ScriptedLLM
from cora.prompts import format_tool_call as tc


def client(replies):
    main.set_llm(ScriptedLLM(replies))
    main._sessions.clear()
    return TestClient(main.app)


def test_health_and_policy():
    c = client(["hi"])
    assert c.get("/health").json()["status"] == "ok"
    assert "R4_explicit_confirmation" in c.get("/policy").json()["rules"]
    assert c.get("/").status_code == 200


def test_order_lookup_with_and_without_hash():
    c = client(["hi"])
    assert c.get("/orders/%23W7017301").json()["status"] == "pending"
    assert c.get("/orders/W7017301").json()["user_id"] == "mei_martin_4260"
    assert c.get("/orders/W0000000").status_code == 404


def test_policy_check_endpoint():
    c = client(["hi"])
    r = c.post("/policy/check", json={"tool": "cancel_pending_order",
                                       "arguments": {"order_id": "#W3288665", "reason": "no longer needed"},
                                       "verified_user_id": "mei_martin_4260", "last_customer_message": "yes"}).json()
    assert r["allowed"] is False and r["rule"] == "R5_cancel_pending_only"


def test_chat_flow_and_audit():
    c = client([
        tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}),
        tc("cancel_pending_order", {"order_id": "#W3288665", "reason": "ordered by mistake"}),
        "Sorry, order #W3288665 has already been processed, so it can't be cancelled.",
    ])
    r = c.post("/chat", json={"message": "mei.martin4637@example.com - cancel #W3288665, yes do it"}).json()
    sid = r["session_id"]
    assert r["actions"][-1]["outcome"] == "blocked"
    a = c.get(f"/audit/{sid}").json()
    assert a["summary"]["blocked"] == 1 and a["summary"]["executed"] == 1
    assert c.get(f"/orders/W3288665?session_id={sid}").json()["status"] == "processed"
    info = c.get(f"/sessions/{sid}").json()
    assert info["verified_user"] == "mei_martin_4260" and "#W3288665" in info["touched_orders"]
    assert c.post(f"/sessions/{sid}/reset").json()["reset"]
    assert c.get(f"/audit/{sid}").json()["entries"] == []


def test_unknown_session_404():
    c = client(["hi"])
    assert c.post("/chat", json={"message": "hi", "session_id": "nope"}).status_code == 404


def test_chat_reports_awaiting_confirmation():
    c = client(["To confirm: cancel order #W7017301 as no longer needed. Shall I proceed (yes/no)?"])
    r = c.post("/chat", json={"message": "cancel #W7017301"}).json()
    assert r["awaiting_confirmation"] is True
    demo = c.get("/demo/customers").json()
    assert all("order" in s and "customer" in s for s in demo["scripts"])


def test_confirm_endpoint():
    cancel = tc("cancel_pending_order", {"order_id": "#W7017301", "reason": "no longer needed"})
    c = client([tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}), cancel])
    r = c.post("/chat", json={"message": "mei.martin4637@example.com, cancel #W7017301"}).json()
    sid, pa = r["session_id"], r["pending_action"]
    assert pa["tool"] == "cancel_pending_order" and pa["summary"].startswith("cancel order #W7017301")
    assert c.post(f"/sessions/{sid}/confirm", json={"action_id": "pa_wrong", "decision": "confirm"}).status_code == 409
    out = c.post(f"/sessions/{sid}/confirm", json={"action_id": pa["id"], "decision": "confirm"}).json()
    assert out["pending_action"] is None and out["actions"][0]["outcome"] == "executed"
    assert c.get(f"/orders/W7017301?session_id={sid}").json()["status"] == "cancelled"
    assert c.get(f"/audit/{sid}").json()["summary"]["pending"] == 1
    assert c.post(f"/sessions/{sid}/confirm", json={"action_id": pa["id"], "decision": "confirm"}).status_code == 409


def test_discard_endpoint():
    cancel = tc("cancel_pending_order", {"order_id": "#W7017301", "reason": "no longer needed"})
    c = client([tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}), cancel])
    r = c.post("/chat", json={"message": "mei.martin4637@example.com, cancel #W7017301"}).json()
    out = c.post(f"/sessions/{r['session_id']}/confirm",
                 json={"action_id": r["pending_action"]["id"], "decision": "discard"}).json()
    assert out["actions"][0]["outcome"] == "discarded"
    assert c.get(f"/orders/W7017301?session_id={r['session_id']}").json()["status"] == "pending"
