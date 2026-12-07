"""HarnessAgent：接入 τ²-bench 半双工 agent 接口的电商客服 agent。

和 τ²-bench 自带的 LLMAgent 用同一个模型、同一份系统提示（policy 原文 + 官方指令），
区别只在模型外面这一层 harness：

    用户/工具消息 ──> [记录 trace、工具报错结构化]
                    ──> [上下文压缩：超预算则把早期对话换成结构化摘要]
                    ──> LLM 调用（瞬时错误有界重试）
                    ──> [工具调用检查：schema 校验 → 预算 → 死循环 → 写操作确认护栏]
                         ├─ 全部放行：返回给编排器，由环境执行
                         └─ 有拦截：不执行，把结构化拦截原因当作工具结果喂回模型，回合内重试；
                            重试次数用尽则强制模型用文字回复用户

拦截产生的"内部消息"只存在 agent 自己的状态里，编排器和环境看不到，
所以 τ²-bench 的评分只看真正执行过的工具调用和数据库终态。
"""

from __future__ import annotations

import copy
import itertools
import os
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from loguru import logger

from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    SystemMessage,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.utils.llm_utils import generate

from ecom_harness.config import HarnessConfig
from ecom_harness.guardrail import check_write_confirmation
from ecom_harness.memory import build_prompt_view, estimate_total, maybe_compress
from ecom_harness.tool_policy import ToolCallPolicy, structure_tool_error
from ecom_harness.trace import TraceWriter

# 被视为"瞬时错误、值得重试"的异常类名（LiteLLM / httpx 的异常类），按名字判断以免强依赖具体版本
TRANSIENT_ERROR_NAMES = {
    "RateLimitError",
    "APIConnectionError",
    "InternalServerError",
    "ServiceUnavailableError",
    "Timeout",
    "APITimeoutError",
    "ReadTimeout",
    "ConnectTimeout",
    "JSONDecodeError",  # 模型偶尔吐出非法 JSON 的工具参数，重新生成一次即可
}

FORCE_TEXT_NOTE = (
    "[HARNESS] Your tool calls in this turn were blocked several times. Do not call any tool now. "
    "Write a message to the customer instead (for example: summarize the action and ask for "
    "explicit confirmation, or ask for the missing information)."
)

_trace_counter = itertools.count()


@dataclass
class HarnessState:
    """agent 的私有状态。messages 是完整历史（含被拦截的内部消息），用于护栏判断和压缩。"""

    system_messages: list[SystemMessage]
    messages: list[Any]
    policy: ToolCallPolicy
    compressed_upto: int = 0
    memory_summary: Optional[str] = None
    tool_names_by_id: dict[str, str] = field(default_factory=dict)
    stats: dict[str, int] = field(
        default_factory=lambda: {
            "llm_calls": 0, "tool_calls": 0, "blocks_guardrail": 0, "blocks_loop": 0,
            "blocks_budget": 0, "blocks_invalid": 0, "compressions": 0, "api_retries": 0,
            "forced_text": 0, "tool_errors": 0,
        }
    )


class HarnessAgent(LLMConfigMixin, HalfDuplexAgent[HarnessState]):
    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
        config: Optional[HarnessConfig] = None,
        task_id: str = "unknown",
        variant: str = "harness",
        generate_fn: Callable[..., AssistantMessage] = generate,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self.config = config or HarnessConfig()
        self.task_id = task_id
        self.variant = variant
        self._generate = generate_fn  # 单测里注入假的 LLM
        self._sleep = sleep_fn
        self.tool_schemas = {
            t.name: t.openai_schema["function"].get("parameters", {}) for t in tools
        }
        self.trace: TraceWriter = TraceWriter(None)

    # ------------------------------------------------------------------ 接口方法
    @property
    def system_prompt(self) -> str:
        # 与 τ²-bench 基线 LLMAgent 完全相同的系统提示，保证对比只差 harness
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=AGENT_INSTRUCTION)

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> HarnessState:
        trace_path = None
        if self.config.trace_dir:
            name = f"task{self.task_id}_{next(_trace_counter):03d}_{uuid.uuid4().hex[:6]}.jsonl"
            trace_path = Path(self.config.trace_dir) / name
        self.trace = TraceWriter(trace_path)
        self.trace.log(
            "session_start", task_id=self.task_id, variant=self.variant, model=self.llm,
            config={k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in vars(self.config).items()},
        )
        return HarnessState(
            system_messages=[SystemMessage(role="system", content=self.system_prompt)],
            messages=list(message_history or []),
            policy=ToolCallPolicy(
                tool_schemas=self.tool_schemas,
                max_tool_calls=self.config.max_tool_calls,
                max_identical_calls=self.config.max_identical_calls,
            ),
        )

    def stop(self, message=None, state: Optional[HarnessState] = None) -> None:
        self.trace.log("session_end", stats=state.stats if state else None)

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: HarnessState
    ) -> tuple[AssistantMessage, HarnessState]:
        self._ingest(message, state)
        turn_calls: list[dict] = []  # 本回合所有 LLM 调用的 usage，挂到返回消息上便于离线统计
        turn_blocks: list[dict] = []

        for attempt in range(self.config.max_inner_attempts + 1):
            force_text = attempt == self.config.max_inner_attempts
            reply = self._call_llm(state, turn_calls, force_text=force_text)
            if force_text and reply.tool_calls:
                # 兜底：强制文字回复时模型仍想调工具，就丢掉工具调用，只保留/补一句文字
                reply = AssistantMessage(
                    role="assistant",
                    content=(reply.content or "").strip()
                    or "Before I proceed, could you please confirm the exact details of your request?",
                    raw_data=reply.raw_data, usage=reply.usage, cost=reply.cost,
                )
            if not reply.tool_calls:
                return self._finish(reply, state, turn_calls, turn_blocks)
            decisions = self._check_tool_calls(reply, state)
            if all(d is None for d in decisions):
                for tc in reply.tool_calls:
                    state.policy.record(tc.name, tc.arguments)
                    state.tool_names_by_id[tc.id] = tc.name
                    state.stats["tool_calls"] += 1
                    self.trace.log("tool_call", tool=tc.name, args=tc.arguments, tool_call_id=tc.id)
                return self._finish(reply, state, turn_calls, turn_blocks)
            # 有调用被拦截：整条消息都不执行，给每个调用回一条结构化工具结果
            state.messages.append(reply)
            for tc, d in zip(reply.tool_calls, decisions):
                if d is None:
                    content = '{"error": "NOT_EXECUTED", "reason": "Another tool call in the same message was blocked. Make one tool call at a time."}'
                else:
                    kind, content = d
                    state.stats[f"blocks_{kind}"] += 1
                    turn_blocks.append({"kind": kind, "tool": tc.name})
                    self.trace.log("block", kind=kind, tool=tc.name, args=tc.arguments, detail=content)
                state.messages.append(
                    ToolMessage(id=tc.id, role="tool", content=content, requestor="assistant", error=True)
                )
        raise AssertionError("unreachable")  # 最后一次 attempt 一定是 force_text，不会再有工具调用

    # ------------------------------------------------------------------ 内部步骤
    def _ingest(self, message: ValidAgentInputMessage, state: HarnessState) -> None:
        """接收用户/工具消息：写 trace；工具报错改写成结构化 JSON（只改 agent 视图里的副本）。"""
        incoming = message.tool_messages if isinstance(message, MultiToolMessage) else [message]
        for m in incoming:
            if isinstance(m, UserMessage):
                state.policy.note_user_message()
                self.trace.log("user_message", content=m.content)
                state.messages.append(m)
            elif isinstance(m, ToolMessage):
                name = state.tool_names_by_id.get(m.id, "?")
                self.trace.log(
                    "tool_result", tool=name, tool_call_id=m.id, error=m.error,
                    content=(m.content or "")[:2000],
                )
                if m.error:
                    state.stats["tool_errors"] += 1
                    m = m.model_copy(update={"content": structure_tool_error(name, m.content)})
                state.messages.append(m)
            elif m is not None:
                state.messages.append(m)

    def _maybe_compress(self, state: HarnessState) -> None:
        if not self.config.enable_compression:
            return
        res = maybe_compress(
            state.messages, state.compressed_upto, self.config.context_budget_tokens,
            self.config.keep_recent_messages, state.memory_summary,
        )
        if res is None:
            return
        state.compressed_upto, state.memory_summary = res.cut_index, res.summary
        state.stats["compressions"] += 1
        self.trace.log(
            "compression", cut_index=res.cut_index, total_messages=len(state.messages),
            tokens_before=res.tokens_before, tokens_after=res.tokens_after, summary=res.summary,
        )

    def _call_llm(self, state: HarnessState, turn_calls: list, force_text: bool) -> AssistantMessage:
        self._maybe_compress(state)
        view = build_prompt_view(
            state.system_messages, state.messages, state.compressed_upto, state.memory_summary
        )
        kwargs = dict(self.llm_args or {})
        kwargs["num_retries"] = 0  # 重试由 harness 自己管，便于计数和写 trace
        if force_text:
            view = view + [SystemMessage(role="system", content=FORCE_TEXT_NOTE)]
            kwargs["tool_choice"] = "none"
            state.stats["forced_text"] += 1
            self.trace.log("forced_text")
        est = estimate_total(view)
        for retry in range(self.config.max_api_retries + 1):
            t0 = time.perf_counter()
            try:
                reply = self._generate(
                    model=self.llm, tools=self.tools, messages=view, call_name="harness_agent", **kwargs
                )
                break
            except Exception as e:  # noqa: BLE001 —— 只对瞬时错误重试，其余原样抛出
                transient = type(e).__name__ in TRANSIENT_ERROR_NAMES or "overloaded" in str(e).lower()
                if not transient or retry == self.config.max_api_retries:
                    self.trace.log("llm_error", error=type(e).__name__, message=str(e)[:500], retry=retry)
                    raise
                delay = self.config.retry_base_delay * (2**retry) * (0.5 + random.random())
                state.stats["api_retries"] += 1
                self.trace.log("api_retry", error=type(e).__name__, message=str(e)[:300], retry=retry + 1, sleep=round(delay, 2))
                self._sleep(delay)
        latency = time.perf_counter() - t0
        usage = _usage_from(reply)
        state.stats["llm_calls"] += 1
        turn_calls.append(usage)
        self.trace.log(
            "llm_call", latency_s=round(latency, 3), est_prompt_tokens=est,
            prompt_messages=len(view), usage=usage,
            output_text=(reply.content or "")[:500],
            tool_calls=[{"name": tc.name, "args": tc.arguments} for tc in reply.tool_calls or []],
        )
        return reply

    def _check_tool_calls(self, reply: AssistantMessage, state: HarnessState) -> list:
        """对每个工具调用依次做：schema 校验 → 预算 → 死循环 → 写操作确认。
        返回列表，None 表示放行，否则为 (拦截类型, 结构化错误 JSON)。"""
        out: list = []
        for tc in reply.tool_calls:
            d = state.policy.check(tc.name, tc.arguments)
            if not d.allowed:
                out.append((d.kind, d.to_tool_error(tc.name)))
                continue
            if self.config.enable_guardrail and tc.name in self.config.write_tools:
                g = check_write_confirmation(tc.name, tc.arguments, state.messages)
                if not g.allowed:
                    out.append(("guardrail", g.to_tool_error(tc.name)))
                    continue
                self.trace.log(
                    "guardrail_pass", tool=tc.name, args=tc.arguments,
                    confirmation=g.confirmation_text, summary=(g.summary_text or "")[:500],
                )
            out.append(None)
        return out

    def _finish(self, reply: AssistantMessage, state: HarnessState, turn_calls: list, turn_blocks: list):
        """把最终消息记入历史，并在 raw_data 里附上本回合 harness 统计（会被 τ²-bench 存进 results.json）。"""
        reply = copy.copy(reply)
        raw = dict(reply.raw_data or {})
        raw["harness"] = {
            "variant": self.variant,
            "trace_file": str(self.trace.path) if self.trace.path else None,
            "turn_llm_calls": turn_calls,
            "turn_blocks": turn_blocks,
            "cumulative_stats": dict(state.stats),
        }
        reply.raw_data = raw
        state.messages.append(reply)
        if not reply.tool_calls:
            self.trace.log("agent_message", content=reply.content)
        return reply, state


def _usage_from(reply: AssistantMessage) -> dict:
    """从 LiteLLM 原始响应里取 token 用量（含缓存读写），用于成本核算。"""
    u = ((reply.raw_data or {}).get("usage")) or reply.usage or {}
    return {
        "prompt_tokens": u.get("prompt_tokens", 0) or 0,
        "completion_tokens": u.get("completion_tokens", 0) or 0,
        "cache_read": u.get("cache_read_input_tokens", 0) or 0,
        "cache_write": u.get("cache_creation_input_tokens", 0) or 0,
    }


# ---------------------------------------------------------------------- 工厂函数
VARIANTS: dict[str, dict] = {
    "harness": {},
    "harness_noguard": {"enable_guardrail": False},
    "harness_nocompress": {"enable_compression": False},
}


def make_factory(variant: str, base_config: Optional[HarnessConfig] = None):
    """生成注册到 τ²-bench registry 的工厂函数。trace 目录从环境变量 ECOM_TRACE_DIR 读取。"""

    def factory(tools, domain_policy, **kwargs):
        cfg = copy.deepcopy(base_config or HarnessConfig())
        for k, v in VARIANTS[variant].items():
            setattr(cfg, k, v)
        cfg.trace_dir = os.environ.get("ECOM_TRACE_DIR") or cfg.trace_dir
        task = kwargs.get("task")
        return HarnessAgent(
            tools=tools, domain_policy=domain_policy, llm=kwargs.get("llm"),
            llm_args=kwargs.get("llm_args"), config=cfg,
            task_id=str(task.id) if task is not None else "unknown", variant=variant,
        )

    factory.__name__ = f"create_{variant}_agent"
    return factory


logger.debug("ecom_harness.agent loaded")
