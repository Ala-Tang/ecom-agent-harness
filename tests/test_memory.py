"""上下文压缩：触发条件、切分点、摘要保留关键约束。"""

import json

from conftest import agent_call, agent_text, tool_result, user
from tau2.data_model.message import SystemMessage, ToolMessage, UserMessage

from ecom_harness.memory import build_memory_summary, build_prompt_view, choose_cut, estimate_total, maybe_compress

ORDER = {
    "order_id": "#W2378156", "user_id": "yusuf_rossi_9620", "status": "delivered",
    "items": [{"name": "Mechanical Keyboard", "product_id": "1656367028", "item_id": "1151293680",
               "price": 272.33, "options": {"switch type": "linear", "backlight": "RGB"}}],
    "fulfillments": [{"tracking_id": ["843053632392"], "item_ids": ["1151293680"]}],
    "payment_history": [{"transaction_type": "payment", "amount": 272.33, "payment_method_id": "credit_card_9513926"}],
}
USER = {"user_id": "yusuf_rossi_9620", "email": "y@example.com", "address": {"zip": "19122"},
        "payment_methods": {"credit_card_9513926": {"source": "credit_card", "id": "credit_card_9513926", "brand": "visa", "last_four": "2478"}},
        "orders": ["#W2378156"]}
PRODUCT = {"name": "Mechanical Keyboard", "product_id": "1656367028", "variants": {
    "7706410293": {"item_id": "7706410293", "options": {"switch type": "clicky", "backlight": "none"}, "available": True, "price": 269.16},
    "9999999999": {"item_id": "9999999999", "options": {"switch type": "clicky", "backlight": "RGB"}, "available": False, "price": 280.0}}}


def long_history():
    filler = "x" * 2000  # 让对话变长以触发压缩
    return [
        agent_text("Hi! How can I help you today?"),
        user("I want to exchange my keyboard for a clicky one. I'm Yusuf Rossi, zip 19122."),
        agent_call("find_user_id_by_name_zip", {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}, "c1"),
        tool_result("c1", "yusuf_rossi_9620"),
        agent_call("get_user_details", {"user_id": "yusuf_rossi_9620"}, "c2"),
        tool_result("c2", json.dumps(USER)),
        agent_call("get_order_details", {"order_id": "#W2378156"}, "c3"),
        tool_result("c3", json.dumps(ORDER)),
        agent_call("get_product_details", {"product_id": "1656367028"}, "c4"),
        tool_result("c4", json.dumps(PRODUCT)),
        agent_text("I can exchange keyboard item 1151293680 in order #W2378156 for clicky item 7706410293. Confirm?"),
        user("Also, before that, tell me about the thermostat. " + filler),
        agent_text("Sure. " + filler),
        user("ok what else"),
        agent_text("Anything else?"),
        user("That's all for now."),
        agent_text("Great."),
        user("bye"),
    ]


def test_estimate_tokens_monotonic():
    h = long_history()
    assert estimate_total(h) > estimate_total(h[:5]) > 0


def test_no_compression_under_budget():
    assert maybe_compress(long_history()[:4], 0, budget_tokens=100_000, keep_recent=4, current_summary=None) is None


def test_cut_lands_on_user_message_and_never_orphans_tool_results():
    h = long_history()
    for keep in range(1, len(h)):
        cut = choose_cut(h, keep)
        assert cut == 0 or isinstance(h[cut], UserMessage)
        assert not (cut < len(h) and isinstance(h[cut], ToolMessage))


def test_compression_keeps_key_constraints():
    h = long_history()
    res = maybe_compress(h, 0, budget_tokens=500, keep_recent=4, current_summary=None)
    assert res is not None and res.cut_index > 0
    assert res.tokens_after < res.tokens_before
    s = res.summary
    # 身份已验证 + user_id
    assert "Verified via lookup tool: user_id=yusuf_rossi_9620" in s
    # 订单号、状态、item_id、支付方式、物流单号
    for needle in ("#W2378156", "status=delivered", "1151293680", "credit_card_9513926", "843053632392"):
        assert needle in s
    # 可换的款式（只列 available 的）
    assert "7706410293" in s and "9999999999" not in s
    # 用户原始诉求
    assert "exchange my keyboard for a clicky one" in s



def test_summary_keeps_pending_confirmation():
    # 历史停在 agent 刚提出换货方案、等待用户确认的位置
    s = build_memory_summary(long_history()[:11])
    assert "Pending" in s and "for clicky item 7706410293. Confirm?" in s


def test_summary_records_executed_writes_and_blocks():
    h = [
        user("cancel #W1 please, yes"),
        agent_call("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, "a"),
        tool_result("a", json.dumps({"error": "BLOCKED_BY_HARNESS", "reason": "not confirmed"}), error=True),
        agent_text("I will cancel #W1. Confirm?"), user("yes"),
        agent_call("cancel_pending_order", {"order_id": "#W1", "reason": "no longer needed"}, "b"),
        tool_result("b", json.dumps({"order_id": "#W1", "status": "cancelled"})),
    ]
    s = build_memory_summary(h)
    assert "Write actions already executed" in s and "cancel_pending_order" in s and "-> OK" in s
    assert "blocked: not confirmed" in s
    assert "#W1: status=cancelled" in s
    assert "NOT yet verified" in s  # 这段历史里没有身份验证


def test_prompt_view_inserts_summary_after_system():
    sys_msg = SystemMessage(role="system", content="policy")
    h = long_history()
    view = build_prompt_view([sys_msg], h, compressed_upto=5, summary="MEMORY")
    assert view[0] is sys_msg and view[1].role == "system" and view[1].content == "MEMORY"
    assert view[2:] == h[5:]
    assert build_prompt_view([sys_msg], h, 0, None)[1:] == h
