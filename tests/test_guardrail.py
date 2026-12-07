"""写操作确认护栏。"""

import json

import pytest
from conftest import agent_call, agent_text, tool_result, user

from ecom_harness.guardrail import check_write_confirmation, is_affirmative

CANCEL = ("cancel_pending_order", {"order_id": "#W123", "reason": "no longer needed"})


@pytest.mark.parametrize("text", ["yes", "Yes, please go ahead.", "I confirm.", "Sure, do it", "That's right, proceed",
    # 评测中发现的误拦：用户先复述取消原因 "No longer needed" 再说 yes（已修复）
    '"No longer needed." Yes, cancel it.', '"No longer needed" works. Yes, please cancel order #W9373487.'])
def test_affirmative(text):
    assert is_affirmative(text)


@pytest.mark.parametrize("text", ["no", "Wait, let me check", "I'm not sure", "Actually, yes but change it", "What is the price?", ""])
def test_not_affirmative(text):
    assert not is_affirmative(text)


def test_blocks_when_user_never_confirmed():
    history = [user("Cancel order #W123 please"), agent_call("find_user_id_by_email", {"email": "a@b.c"}), tool_result("c1", "u1")]
    d = check_write_confirmation(*CANCEL, history)
    assert not d.allowed
    err = json.loads(d.to_tool_error("cancel_pending_order"))
    assert err["rule"] == "confirm_before_write"


def test_blocks_when_summary_lacks_order_id():
    history = [user("cancel my order"), agent_text("I can cancel your order. Shall I?"), user("yes")]
    d = check_write_confirmation(*CANCEL, history)
    assert not d.allowed and "#W123" in d.reason


def test_blocks_when_user_said_no():
    history = [user("cancel"), agent_text("I will cancel order #W123 (reason: no longer needed). Confirm?"), user("No, wait.")]
    assert not check_write_confirmation(*CANCEL, history).allowed


def test_allows_after_summary_and_yes():
    history = [
        user("cancel"),
        agent_text("I will cancel order #W123 with reason 'no longer needed'. Do you confirm (yes/no)?"),
        user("Yes, go ahead."),
    ]
    d = check_write_confirmation(*CANCEL, history)
    assert d.allowed and d.confirmation_text == "Yes, go ahead."


def test_one_confirmation_covers_multiple_listed_orders():
    history = [user("cancel both"), agent_text("I'll cancel #W123 and #W456. Confirm?"), user("yes")]
    assert check_write_confirmation("cancel_pending_order", {"order_id": "#W123", "reason": "x"}, history).allowed
    # 第一单执行后（中间插入了工具调用和结果），同一个确认仍然覆盖第二单
    history += [agent_call("cancel_pending_order", {"order_id": "#W123", "reason": "x"}), tool_result("c1", "{}")]
    assert check_write_confirmation("cancel_pending_order", {"order_id": "#W456", "reason": "x"}, history).allowed
    # 但摘要里没提到的订单不行
    assert not check_write_confirmation("cancel_pending_order", {"order_id": "#W789", "reason": "x"}, history).allowed


def test_order_id_match_ignores_hash_and_case():
    history = [user("x"), agent_text("Cancel order w123 for you? Please confirm."), user("yes")]
    assert check_write_confirmation(*CANCEL, history).allowed


def test_address_change_requires_zip_in_summary():
    args = {"user_id": "u1", "address1": "1 Main St", "address2": "", "city": "Austin", "state": "TX", "country": "USA", "zip": "78701"}
    bad = [user("x"), agent_text("I'll update your address to 1 Main St, Austin. OK?"), user("yes")]
    good = [user("x"), agent_text("I'll update your address to 1 Main St, Austin, TX 78701. OK?"), user("yes")]
    assert not check_write_confirmation("modify_user_address", args, bad).allowed
    assert check_write_confirmation("modify_user_address", args, good).allowed
