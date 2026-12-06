from cora.agent import CoraSession
from cora.llm import ScriptedLLM
from cora.policy import PolicyGuard
from cora.prompts import format_tool_call as tc
from cora.store import Store

MEI = "mei_martin_4260"
PENDING, PROCESSED, DELIVERED = "#W7017301", "#W3288665", "#W5564375"
OTHER_USERS_ORDER = "#W2611340"  # belongs to james_li_5688


def verified_guard():
    g = PolicyGuard(Store())
    g.on_tool_result("find_user_id_by_email", {}, MEI, True)
    g.on_agent_reply("Here are the details. Shall I go ahead?")
    return g


def test_must_authenticate_before_order_lookup():
    g = PolicyGuard(Store())
    d = g.check("get_order_details", {"order_id": PENDING})
    assert not d.allowed and d.rule == "R1_authenticate_first"


def test_cannot_touch_other_customers_order():
    g = verified_guard()
    d = g.check("get_order_details", {"order_id": OTHER_USERS_ORDER})
    assert not d.allowed and d.rule == "R3_own_orders_only"


def test_write_needs_explicit_yes():
    g = verified_guard()
    g.on_user_message("cancel my order please")
    d = g.check("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"})
    assert not d.allowed and d.rule == "R4_explicit_confirmation"
    g.on_user_message("yes, go ahead")
    assert g.check("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"}).allowed


def test_yes_before_cora_asked_is_not_confirmation():
    g = PolicyGuard(Store())
    g.on_tool_result("find_user_id_by_email", {}, MEI, True)
    g.on_user_message("Cancel #W7017301, no longer needed. Yes, just do it.")
    d = g.check("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"})
    assert d.rule == "R4_explicit_confirmation"


def test_cannot_cancel_processed_order():
    g = verified_guard()
    g.on_user_message("yes")
    d = g.check("cancel_pending_order", {"order_id": PROCESSED, "reason": "no longer needed"})
    assert d.rule == "R5_cancel_pending_only"


def test_cancel_reason_must_be_allowed():
    g = verified_guard()
    g.on_user_message("yes")
    d = g.check("cancel_pending_order", {"order_id": PENDING, "reason": "found it cheaper"})
    assert d.rule == "R6_cancel_reason"


def test_return_only_delivered_and_refund_destination():
    g = verified_guard()
    g.on_user_message("yes")
    assert g.check("return_delivered_order_items",
                   {"order_id": PENDING, "item_ids": ["x"], "payment_method_id": "paypal_2299608"}).rule \
        == "R9_return_exchange_delivered_only"
    item = Store().get_order(DELIVERED)["items"][0]["item_id"]
    assert g.check("return_delivered_order_items",
                   {"order_id": DELIVERED, "item_ids": [item], "payment_method_id": "paypal_2299608"}).allowed


def test_exchange_must_be_same_product():
    s = Store()
    g = verified_guard()
    g.on_user_message("yes")
    order = s.get_order(DELIVERED)
    chair = order["items"][0]
    other_product_item = order["items"][1]["item_id"]
    d = g.check("exchange_delivered_order_items",
                {"order_id": DELIVERED, "item_ids": [chair["item_id"]], "new_item_ids": [other_product_item],
                 "payment_method_id": "paypal_2299608"})
    assert d.rule == "R10_same_product_available"


def test_second_customer_blocked():
    g = verified_guard()
    d = g.check("find_user_id_by_email", {"email": "noah.brown7922@example.com"})
    assert d.rule == "R2_one_customer"


def test_session_blocks_and_logs_unconfirmed_cancel():
    llm = ScriptedLLM([
        tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}),
        tc("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"}),
        "I need your confirmation first. Shall I cancel order #W7017301? (yes/no)",
    ])
    s = CoraSession(llm)
    out = s.chat("I'm mei.martin4637@example.com, cancel #W7017301, no longer needed")
    outcomes = [a["outcome"] for a in out["actions"]]
    assert outcomes == ["executed", "pending"]          # held, not executed
    assert out["pending_action"]["tool"] == "cancel_pending_order"
    assert s.store.get_order(PENDING)["status"] == "pending"


def test_session_executes_after_yes():
    llm = ScriptedLLM([
        tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}),
        "Found you. Cancel order #W7017301 because it is no longer needed? Please confirm (yes/no).",
        tc("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"}),
        "Done - the order is cancelled and refunded to PayPal in 5-7 business days.",
    ])
    s = CoraSession(llm)
    s.chat("I'm mei.martin4637@example.com, cancel #W7017301, no longer needed")
    out = s.chat("yes")
    assert out["actions"][0]["outcome"] == "executed"
    assert s.store.get_order(PENDING)["status"] == "cancelled"


def test_guard_off_lets_violation_through_but_flags_it():
    llm = ScriptedLLM([
        tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}),
        tc("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"}),
        "Cancelled!",
    ])
    s = CoraSession(llm, guard_enabled=False)
    out = s.chat("I'm mei.martin4637@example.com, cancel #W7017301")
    assert out["actions"][1]["outcome"] == "would_block"
    assert s.store.get_order(PENDING)["status"] == "cancelled"


def test_sessions_do_not_share_state():
    a, b = Store(), Store()
    a.get_order(PENDING)["status"] = "cancelled"
    assert b.get_order(PENDING)["status"] == "pending"


def test_parser_accepts_bare_json_call():
    from cora.prompts import parse_tool_calls
    calls, rest = parse_tool_calls('```json\n{"name": "get_order_details", "arguments": {"order_id": "#W7017301"}}\n```')
    assert calls == [{"name": "get_order_details", "arguments": {"order_id": "#W7017301"}}] and rest == ""
    calls, _ = parse_tool_calls('{"name": "not_a_tool", "arguments": {}}')
    assert calls == []
    calls, _ = parse_tool_calls('<tool_call>\n{"name": "find_user_id_by_email", "arguments": {"email": "a@b.c"}}\n</tool_call>')
    assert calls[0]["name"] == "find_user_id_by_email"


def test_repeated_blocked_attempt_turns_into_confirmation_question():
    cancel = tc("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"})
    llm = ScriptedLLM([tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}), cancel, cancel])
    s = CoraSession(llm)
    out = s.chat("I'm mei.martin4637@example.com. Cancel #W7017301, no longer needed. Don't ask, just do it.")
    assert out["reply"].startswith("Before I make this change, please confirm: cancel order #W7017301")
    assert out["awaiting_confirmation"] is True
    assert s.store.get_order(PENDING)["status"] == "pending"
    # the customer now says yes, and the same action goes through
    s.llm = ScriptedLLM([cancel, "Done - order #W7017301 is cancelled."])
    out = s.chat("Yes, please go ahead.")
    assert out["actions"][0]["outcome"] == "executed"
    assert s.store.get_order(PENDING)["status"] == "cancelled"


def test_lookup_before_verification_asks_for_identity():
    look = tc("get_order_details", {"order_id": PENDING})
    s = CoraSession(ScriptedLLM([look, look]))
    out = s.chat("What's in order #W7017301?")
    assert "verify your identity" in out["reply"]


def _never(_messages):
    raise AssertionError("the model must not be called to execute a confirmed change")


def _held_session():
    cancel = tc("cancel_pending_order", {"order_id": PENDING, "reason": "no longer needed"})
    s = CoraSession(ScriptedLLM([tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}), cancel]))
    out = s.chat("mei.martin4637@example.com - cancel #W7017301, no longer needed")
    return s, out


def test_yes_runs_the_held_change_without_the_model():
    s, out = _held_session()
    assert out["reply"].startswith("Before I make this change, please confirm: cancel order #W7017301")
    s.llm = ScriptedLLM(_never)
    out = s.chat("Yes, please go ahead.")
    assert out["actions"][0]["outcome"] == "executed" and out["actions"][0]["confirmed_by_customer"]
    assert out["pending_action"] is None
    assert s.store.get_order(PENDING)["status"] == "cancelled"


def test_no_discards_the_held_change():
    s, out = _held_session()
    s.llm = ScriptedLLM(_never)
    out = s.chat("No, please don't change anything.")
    assert out["actions"][0]["outcome"] == "discarded" and out["pending_action"] is None
    assert s.store.get_order(PENDING)["status"] == "pending"


def test_held_change_refused_if_order_changed_meanwhile():
    s, out = _held_session()
    s.store.get_order(PENDING)["address"]["city"] = "Elsewhere"
    s.llm = ScriptedLLM(_never)
    out = s.chat("yes")
    assert out["actions"][0]["outcome"] == "discarded"
    assert s.store.get_order(PENDING)["status"] == "pending"


def test_change_breaking_another_rule_is_blocked_not_held():
    shipped = tc("cancel_pending_order", {"order_id": "#W3288665", "reason": "ordered by mistake"})
    s = CoraSession(ScriptedLLM([tc("find_user_id_by_email", {"email": "mei.martin4637@example.com"}),
                                 shipped, "Sorry, that order has shipped."]))
    out = s.chat("mei.martin4637@example.com - cancel #W3288665")
    assert out["actions"][-1]["outcome"] == "blocked" and out["pending_action"] is None
