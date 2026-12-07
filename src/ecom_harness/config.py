"""Harness 配置：所有阈值集中在这里，评测脚本和测试都从这里取默认值。"""

from __future__ import annotations

from dataclasses import dataclass, field

# retail 域里会改数据库的工具（来自 τ²-bench retail/tools.py 中 @is_tool(ToolType.WRITE) 的函数）。
# transfer_to_human_agents 是 GENERIC 类型，不改订单数据，所以不在确认护栏范围内。
RETAIL_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "cancel_pending_order",
        "exchange_delivered_order_items",
        "modify_pending_order_address",
        "modify_pending_order_items",
        "modify_pending_order_payment",
        "modify_user_address",
        "return_delivered_order_items",
    }
)


@dataclass
class HarnessConfig:
    """一次对话（一个 task 的一次 trial）里 harness 的各项开关和预算。"""

    # ---- 工具管理 ----
    max_tool_calls: int = 30  # 每个对话最多真正执行多少次工具调用
    max_identical_calls: int = 3  # 同一工具+同一参数累计最多执行几次
    max_inner_attempts: int = 4  # 一个回合内被拦截后最多让模型重试几次，超了就强制改为文字回复

    # ---- 人在回路 / 策略护栏 ----
    enable_guardrail: bool = True
    write_tools: frozenset[str] = field(default_factory=lambda: RETAIL_WRITE_TOOLS)

    # ---- 上下文管理 ----
    enable_compression: bool = True
    context_budget_tokens: int = 2500  # 对话消息部分（不含系统提示和工具定义）的估算 token 上限；故意设得紧，让压缩在长对话里真实触发
    keep_recent_messages: int = 8  # 压缩时保留最近多少条消息原文

    # ---- API 重试 ----
    max_api_retries: int = 4
    retry_base_delay: float = 2.0  # 指数退避的基础秒数

    # ---- trace ----
    trace_dir: str | None = None  # None 表示不写 trace 文件（单测里常用）
