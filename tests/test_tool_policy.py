"""工具预算、死循环检测、参数校验、工具报错结构化。"""

import json

from ecom_harness.tool_policy import ToolCallPolicy, call_key, structure_tool_error

SCHEMAS = {
    "get_order_details": {"properties": {"order_id": {}}, "required": ["order_id"]},
    "cancel_pending_order": {"properties": {"order_id": {}, "reason": {}}, "required": ["order_id", "reason"]},
}


def make(**kw):
    return ToolCallPolicy(tool_schemas=SCHEMAS, **kw)


def test_call_key_ignores_arg_order():
    assert call_key("t", {"a": 1, "b": 2}) == call_key("t", {"b": 2, "a": 1})


def test_budget_blocks_after_limit():
    p = make(max_tool_calls=2)
    for oid in ("#W1", "#W2"):
        assert p.check("get_order_details", {"order_id": oid}).allowed
        p.record("get_order_details", {"order_id": oid})
    d = p.check("get_order_details", {"order_id": "#W3"})
    assert not d.allowed and d.kind == "budget"
    err = json.loads(d.to_tool_error("get_order_details"))
    assert err["error"] == "BLOCKED_BY_HARNESS" and err["rule"] == "tool_call_budget"


def test_consecutive_identical_call_is_a_loop():
    p = make()
    p.record("get_order_details", {"order_id": "#W1"})
    d = p.check("get_order_details", {"order_id": "#W1"})
    assert not d.allowed and d.kind == "loop"


def test_user_message_resets_consecutive_check():
    p = make()
    p.record("get_order_details", {"order_id": "#W1"})
    p.note_user_message()  # 用户说了新话（比如订单状态可能变了），允许再查一次
    assert p.check("get_order_details", {"order_id": "#W1"}).allowed


def test_cumulative_identical_calls_capped():
    p = make(max_identical_calls=2)
    for _ in range(2):
        p.record("get_order_details", {"order_id": "#W1"})
        p.note_user_message()
    d = p.check("get_order_details", {"order_id": "#W1"})
    assert not d.allowed and d.kind == "loop" and "2 times" in d.reason


def test_different_args_not_a_loop():
    p = make()
    p.record("get_order_details", {"order_id": "#W1"})
    assert p.check("get_order_details", {"order_id": "#W2"}).allowed


def test_invalid_tool_and_missing_args():
    p = make()
    d = p.check("delete_everything", {})
    assert not d.allowed and d.kind == "invalid"
    d = p.check("cancel_pending_order", {"order_id": "#W1"})
    assert not d.allowed and "reason" in d.reason
    d = p.check("get_order_details", {"order_id": "#W1", "foo": 1})
    assert not d.allowed and "foo" in d.reason
    assert p.executed == 0  # 被拦截的调用不计入预算


def test_structure_tool_error_is_json():
    out = json.loads(structure_tool_error("cancel_pending_order", "Error: Non-pending order cannot be cancelled"))
    assert out["error"] == "TOOL_EXECUTION_ERROR"
    assert out["tool"] == "cancel_pending_order"
    assert "Non-pending" in out["message"]
