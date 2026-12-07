"""HarnessAgent 端到端（假 LLM）+ trace 写入。"""

import json

import pytest
from conftest import FakeLLM, agent_call, agent_text, tool_result, user
from tau2.data_model.message import AssistantMessage

from ecom_harness.agent import HarnessAgent
from ecom_harness.config import HarnessConfig
from ecom_harness.trace import TraceWriter, read_trace


def make_agent(tools, replies, tmp_path=None, errors=None, **cfg):
    fake = FakeLLM(replies, errors)
    config = HarnessConfig(trace_dir=str(tmp_path) if tmp_path else None, **cfg)
    agent = HarnessAgent(tools=tools, domain_policy="POLICY", llm="fake/model", llm_args={},
                         config=config, task_id="t1", generate_fn=fake, sleep_fn=lambda s: None)
    state = agent.get_init_state([agent_text("Hi! How can I help you today?")])
    return agent, state, fake


CANCEL = {"order_id": "#W1", "reason": "no longer needed"}


def test_unconfirmed_write_is_blocked_and_model_asks_instead(tools, tmp_path):
    agent, state, fake = make_agent(tools, [
        agent_call("cancel_pending_order", CANCEL, "x1"),  # 模型直接想取消 -> 应被拦截
        agent_text("I can cancel order #W1 (reason: no longer needed). Do you confirm?"),
    ], tmp_path)
    msg, state = agent.generate_next_message(user("Please cancel order #W1, I no longer need it."), state)
    # 返回给编排器的是文字消息，被拦截的工具调用没有被交给环境
    assert msg.tool_calls is None and "confirm" in msg.content.lower()
    assert state.stats["blocks_guardrail"] == 1 and state.stats["tool_calls"] == 0
    # 第二次 LLM 调用时，模型能看到结构化的拦截原因
    second_prompt = fake.calls[1]["messages"]
    blocked = [m for m in second_prompt if m.role == "tool"]
    assert json.loads(blocked[-1].content)["rule"] == "confirm_before_write"
    # 拦截被写进 trace
    events = read_trace(next(tmp_path.glob("*.jsonl")))
    assert any(e["event"] == "block" and e["kind"] == "guardrail" for e in events)


def test_confirmed_write_passes_through(tools):
    agent, state, fake = make_agent(tools, [
        agent_text("I will cancel order #W1 (reason: no longer needed). Confirm?"),
        agent_call("cancel_pending_order", CANCEL, "x2"),
    ])
    agent.generate_next_message(user("cancel #W1, no longer needed"), state)
    msg, state = agent.generate_next_message(user("Yes, please."), state)
    assert msg.tool_calls[0].name == "cancel_pending_order"
    assert state.stats["blocks_guardrail"] == 0 and state.stats["tool_calls"] == 1
    assert msg.raw_data["harness"]["cumulative_stats"]["tool_calls"] == 1


def test_guardrail_can_be_disabled(tools):
    agent, state, _ = make_agent(tools, [agent_call("cancel_pending_order", CANCEL)], enable_guardrail=False)
    msg, state = agent.generate_next_message(user("cancel #W1"), state)
    assert msg.tool_calls and state.stats["blocks_guardrail"] == 0


def test_forced_text_after_repeated_blocks(tools):
    replies = [agent_call("cancel_pending_order", CANCEL, f"r{i}") for i in range(2)]
    replies.append(agent_text("Could you confirm cancelling #W1?"))
    agent, state, fake = make_agent(tools, replies, max_inner_attempts=2)
    msg, state = agent.generate_next_message(user("cancel #W1"), state)
    assert msg.content.startswith("Could you confirm")
    assert fake.calls[-1]["kwargs"]["tool_choice"] == "none"  # 最后一次强制不许调工具
    assert state.stats["forced_text"] == 1 and state.stats["blocks_guardrail"] == 2


def test_loop_detection_blocks_repeat(tools):
    agent, state, _ = make_agent(tools, [
        agent_call("get_order_details", {"order_id": "#W1"}, "a"),
        agent_call("get_order_details", {"order_id": "#W1"}, "b"),  # 拿到结果后又原样再查 -> 循环
        agent_text("Your order #W1 is pending."),
    ])
    msg, state = agent.generate_next_message(user("status of #W1?"), state)
    assert msg.tool_calls[0].id == "a"
    msg, state = agent.generate_next_message(tool_result("a", '{"order_id": "#W1", "status": "pending"}'), state)
    assert msg.content == "Your order #W1 is pending." and state.stats["blocks_loop"] == 1


def test_tool_error_is_structured_for_model(tools):
    agent, state, fake = make_agent(tools, [
        agent_call("get_order_details", {"order_id": "#W9"}, "a"),
        agent_text("I couldn't find that order."),
    ])
    agent.generate_next_message(user("status of #W9?"), state)
    agent.generate_next_message(tool_result("a", "Error: Order not found", error=True), state)
    tool_msgs = [m for m in fake.calls[1]["messages"] if m.role == "tool"]
    body = json.loads(tool_msgs[-1].content)
    assert body["error"] == "TOOL_EXECUTION_ERROR" and "Order not found" in body["message"]
    assert state.stats["tool_errors"] == 1


class RateLimitError(Exception):
    """类名与 LiteLLM 的限流异常一致，被 harness 视为瞬时错误。"""


def test_transient_api_errors_are_retried_with_bound(tools):
    agent, state, fake = make_agent(tools, [agent_text("hello")], errors=[RateLimitError("429"), RateLimitError("429")])
    msg, state = agent.generate_next_message(user("hi"), state)
    assert msg.content == "hello" and state.stats["api_retries"] == 2
    agent2, state2, _ = make_agent(tools, [agent_text("x")], errors=[RateLimitError("429")] * 3, max_api_retries=2)
    with pytest.raises(RateLimitError):
        agent2.generate_next_message(user("hi"), state2)


def test_non_transient_error_not_retried(tools):
    agent, state, fake = make_agent(tools, [agent_text("x")], errors=[ValueError("bad request")])
    with pytest.raises(ValueError):
        agent.generate_next_message(user("hi"), state)
    assert len(fake.calls) == 1


def test_compression_triggers_and_shrinks_prompt(tools, tmp_path):
    big = "y" * 3000
    replies = [agent_text(f"answer {i} " + big) for i in range(4)]
    agent, state, fake = make_agent(tools, replies, tmp_path, context_budget_tokens=1500, keep_recent_messages=2)
    for i in range(4):
        agent.generate_next_message(user(f"question {i}"), state)
    assert state.stats["compressions"] >= 1
    last_prompt = fake.calls[-1]["messages"]
    assert any(m.role == "system" and "[HARNESS MEMORY]" in (m.content or "") for m in last_prompt)
    assert len(last_prompt) < len(state.messages) + 1  # 发给模型的视图比完整历史短
    events = read_trace(next(tmp_path.glob("*.jsonl")))
    comp = [e for e in events if e["event"] == "compression"]
    assert comp and comp[0]["tokens_after"] < comp[0]["tokens_before"]


def test_trace_writer_jsonl(tmp_path):
    p = tmp_path / "sub" / "t.jsonl"
    tw = TraceWriter(p)
    tw.log("llm_call", usage={"prompt_tokens": 1})
    tw.log("block", kind="loop")
    tw.log("block", kind="guardrail")
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["event"] == "llm_call"
    assert [json.loads(x)["seq"] for x in lines] == [1, 2, 3]
    assert tw.count("block") == 2 and tw.count("block", kind="loop") == 1


def test_trace_records_full_session(tools, tmp_path):
    agent, state, _ = make_agent(tools, [agent_call("get_order_details", {"order_id": "#W1"}, "a"), agent_text("done")], tmp_path)
    agent.generate_next_message(user("status?"), state)
    agent.generate_next_message(tool_result("a", "{}"), state)
    agent.stop(None, state)
    events = [e["event"] for e in read_trace(next(tmp_path.glob("*.jsonl")))]
    for ev in ("session_start", "user_message", "llm_call", "tool_call", "tool_result", "agent_message", "session_end"):
        assert ev in events
    llm = [e for e in read_trace(next(tmp_path.glob("*.jsonl"))) if e["event"] == "llm_call"][0]
    assert llm["usage"]["prompt_tokens"] == 100 and "latency_s" in llm


def test_returned_message_is_plain_assistant_message(tools):
    agent, state, _ = make_agent(tools, [agent_text("hi")])
    msg, _ = agent.generate_next_message(user("hello"), state)
    assert isinstance(msg, AssistantMessage) and msg.raw_data["harness"]["variant"] == "harness"
