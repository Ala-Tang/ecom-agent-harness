"""离线测试的公共夹具：假 LLM、假工具。全部测试不访问网络、不调用 API。"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# 让 LiteLLM 在 import 时使用本地自带的模型价目表，不去网上拉取，保证测试完全离线
os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tau2.data_model.message import AssistantMessage, ToolCall, ToolMessage, UserMessage  # noqa: E402
from tau2.environment.tool import as_tool  # noqa: E402


# ---- 假工具：签名与 retail 真实工具一致，函数体不会被调用 ----
def get_order_details(order_id: str) -> str:
    """Get order details."""
    return ""


def cancel_pending_order(order_id: str, reason: str) -> str:
    """Cancel a pending order."""
    return ""


def modify_user_address(user_id: str, address1: str, address2: str, city: str, state: str, country: str, zip: str) -> str:
    """Modify the user's default address."""
    return ""


def find_user_id_by_email(email: str) -> str:
    """Find user id by email."""
    return ""


@pytest.fixture
def tools():
    return [as_tool(f) for f in (get_order_details, cancel_pending_order, modify_user_address, find_user_id_by_email)]


def user(text: str) -> UserMessage:
    return UserMessage(role="user", content=text)


def agent_text(text: str) -> AssistantMessage:
    return AssistantMessage(role="assistant", content=text)


def agent_call(name: str, args: dict, call_id: str = "c1") -> AssistantMessage:
    return AssistantMessage(role="assistant", content=None, tool_calls=[ToolCall(id=call_id, name=name, arguments=args)])


def tool_result(call_id: str, content: str, error: bool = False) -> ToolMessage:
    return ToolMessage(id=call_id, role="tool", content=content, requestor="assistant", error=error)


class FakeLLM:
    """按脚本依次返回预设回复的假 LLM，并记录每次被调用时收到的消息和参数。"""

    def __init__(self, replies, errors=None):
        self.replies = list(replies)
        self.errors = list(errors or [])  # 前几次调用要抛出的异常
        self.calls: list[dict] = []

    def __call__(self, model, messages, tools=None, **kwargs):
        self.calls.append({"messages": list(messages), "kwargs": kwargs})
        if self.errors:
            raise self.errors.pop(0)
        reply = self.replies.pop(0)
        reply = reply.model_copy(deep=True)
        reply.raw_data = {"usage": {"prompt_tokens": 100, "completion_tokens": 10,
                                    "cache_read_input_tokens": 80, "cache_creation_input_tokens": 0}}
        return reply
