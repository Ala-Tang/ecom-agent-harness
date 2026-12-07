"""工具管理：参数校验、调用预算、死循环检测、工具错误结构化。

这些检查都发生在工具调用发给 τ²-bench 环境之前；不通过就不执行，
而是把一条结构化 JSON 错误作为"工具结果"喂回模型，让它自己改正。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any


def call_key(name: str, args: dict[str, Any]) -> str:
    """工具名 + 参数（键排序后的 JSON）作为一次调用的指纹，用于判断"重复调用"。"""
    return name + "|" + json.dumps(args, sort_keys=True, ensure_ascii=False)


@dataclass
class PolicyDecision:
    allowed: bool
    kind: str = ""  # invalid / budget / loop
    reason: str = ""

    def to_tool_error(self, tool_name: str) -> str:
        hints = {
            "invalid": "Fix the tool name / arguments according to the tool schema and try again.",
            "budget": (
                "The tool-call budget for this conversation is used up. Do not call more tools: "
                "reply to the customer with what you have, or transfer to a human agent if the "
                "request cannot be completed."
            ),
            "loop": (
                "You already made exactly this call and its result is in the conversation above. "
                "Read that result instead of repeating the call; if it was an error, change the "
                "arguments or ask the customer for the missing information."
            ),
        }
        return json.dumps(
            {
                "error": "BLOCKED_BY_HARNESS",
                "rule": kind_to_rule(self.kind),
                "tool": tool_name,
                "reason": self.reason,
                "what_to_do": hints.get(self.kind, ""),
            },
            ensure_ascii=False,
        )


def kind_to_rule(kind: str) -> str:
    return {"invalid": "tool_schema", "budget": "tool_call_budget", "loop": "loop_detection"}.get(
        kind, kind
    )


@dataclass
class ToolCallPolicy:
    """记录本对话已执行的调用，并据此判断新调用是否放行。"""

    tool_schemas: dict[str, dict]  # 工具名 -> OpenAI 风格 parameters schema
    max_tool_calls: int = 30
    max_identical_calls: int = 3
    executed: int = 0
    counts: dict[str, int] = field(default_factory=dict)
    last_key: str | None = None
    user_spoke_since_last: bool = True

    def note_user_message(self) -> None:
        """用户说话后，"连续重复调用"的判定重新开始。"""
        self.user_spoke_since_last = True

    def check(self, name: str, args: dict[str, Any]) -> PolicyDecision:
        # 1) 工具存在、必填参数齐全
        if name not in self.tool_schemas:
            return PolicyDecision(False, "invalid", f"Unknown tool {name!r}.")
        if not isinstance(args, dict):
            return PolicyDecision(False, "invalid", "Arguments must be a JSON object.")
        required = self.tool_schemas[name].get("required", []) or []
        missing = [p for p in required if p not in args]
        if missing:
            return PolicyDecision(False, "invalid", f"Missing required arguments: {missing}.")
        props = self.tool_schemas[name].get("properties", {}) or {}
        unknown = [p for p in args if props and p not in props]
        if unknown:
            return PolicyDecision(False, "invalid", f"Unknown arguments: {unknown}.")
        # 2) 预算
        if self.executed >= self.max_tool_calls:
            return PolicyDecision(
                False, "budget", f"Tool-call budget of {self.max_tool_calls} reached."
            )
        # 3) 死循环：和上一次调用完全相同且中间用户没说话，或同一调用累计次数超限
        key = call_key(name, args)
        if key == self.last_key and not self.user_spoke_since_last:
            return PolicyDecision(
                False, "loop", "Identical to the previous tool call with no new customer input."
            )
        if self.counts.get(key, 0) >= self.max_identical_calls:
            return PolicyDecision(
                False,
                "loop",
                f"This exact call has already been executed {self.counts[key]} times.",
            )
        return PolicyDecision(True)

    def record(self, name: str, args: dict[str, Any]) -> None:
        """一次调用被放行后登记。"""
        key = call_key(name, args)
        self.executed += 1
        self.counts[key] = self.counts.get(key, 0) + 1
        self.last_key = key
        self.user_spoke_since_last = False


def structure_tool_error(tool_name: str, raw: str | None) -> str:
    """把环境返回的工具报错（原本是一段裸文本）包装成结构化 JSON，提示模型如何处理。"""
    return json.dumps(
        {
            "error": "TOOL_EXECUTION_ERROR",
            "tool": tool_name,
            "message": (raw or "").strip()[:1000],
            "what_to_do": (
                "The tool did not run successfully and nothing was changed. Check the arguments "
                "against the data you looked up (ids, status, availability). Do not retry with "
                "identical arguments; correct them or explain the problem to the customer."
            ),
        },
        ensure_ascii=False,
    )
