"""写操作确认护栏（human-in-the-loop）。

retail 政策原文要求：任何改数据库的动作（取消、修改、退货、换货、改地址）之前，
agent 必须先把动作细节列给用户，并拿到用户明确的 "yes"。
这里不靠"提示词里求模型遵守"，而是在工具调用真正发给环境之前做硬检查：

1. 找到对话里最近一条用户消息，它必须是明确的肯定答复（yes / confirm / go ahead ...），
   且不能以否定或犹豫开头（no / wait / actually ...）。
2. 找到这条用户消息之前、agent 最近一条发给用户的文字消息（即"动作摘要"），
   摘要里必须出现这次写操作的关键标识：订单号；改地址类操作还要求出现新地址的邮编。

不满足就拦截：不执行工具，把结构化的拦截原因作为工具结果返回给模型，让它先去确认。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Sequence

from tau2.data_model.message import AssistantMessage, UserMessage

AFFIRMATIVE_RE = re.compile(
    r"\b(yes|yeah|yep|yup|confirm(?:ed|s)?|i confirm|proceed|go ahead|sure|correct|"
    r"that'?s right|that is right|please do|do it|ok(?:ay)?|sounds good|absolutely|"
    r"definitely|affirmative|let'?s do it|please go ahead)\b",
    re.IGNORECASE,
)
NEGATIVE_START_RE = re.compile(
    r"^\W*(no(?!\s+longer)|nope|not yet|wait|hold on|hang on|actually|don'?t|do not|stop|cancel that)\b",
    re.IGNORECASE,
)
NEGATED_PHRASE_RE = re.compile(
    r"(\bnot|n't|\bnever)\s+(really\s+)?(sure|correct|ok(?:ay)?|right|confirm\w*|proceed)\b",
    re.IGNORECASE,
)


@dataclass
class GuardrailDecision:
    allowed: bool
    reason: str = ""
    confirmation_text: str | None = None  # 作为确认依据的用户原话
    summary_text: str | None = None  # 作为动作摘要的 agent 原话

    def to_tool_error(self, tool_name: str) -> str:
        """拦截时返回给模型的结构化错误（JSON 字符串）。"""
        return json.dumps(
            {
                "error": "BLOCKED_BY_HARNESS",
                "rule": "confirm_before_write",
                "tool": tool_name,
                "reason": self.reason,
                "what_to_do": (
                    "Do NOT call this tool yet. First send the customer a message that lists the "
                    "exact action details (order id, items, new item options, payment method, "
                    "address, reason, as applicable) and ask for an explicit 'yes'. Only call the "
                    "tool after the customer's reply explicitly confirms."
                ),
            },
            ensure_ascii=False,
        )


def _norm(text: str) -> str:
    """规范化：小写、去掉 # 和空白，方便匹配订单号这类标识。"""
    return re.sub(r"[\s#]", "", text.lower())


def required_identifiers(tool_name: str, args: dict[str, Any]) -> list[str]:
    """一次写操作在摘要里必须出现的关键标识。"""
    ids: list[str] = []
    if "order_id" in args and args["order_id"]:
        ids.append(str(args["order_id"]))
    if tool_name in ("modify_user_address", "modify_pending_order_address") and args.get("zip"):
        ids.append(str(args["zip"]))
    return ids


def is_affirmative(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    if NEGATIVE_START_RE.search(text.strip()):
        return False
    # 去掉 "not sure" / "isn't correct" 这类被否定的词组，避免把它们误判成肯定
    stripped = NEGATED_PHRASE_RE.sub(" ", text)
    return bool(AFFIRMATIVE_RE.search(stripped))


def _is_text_to_user(msg: Any) -> bool:
    return isinstance(msg, AssistantMessage) and not msg.tool_calls and bool((msg.content or "").strip())


def check_write_confirmation(
    tool_name: str, args: dict[str, Any], history: Sequence[Any]
) -> GuardrailDecision:
    """判断一次写操作此刻是否已获得用户确认。history 是完整对话（tau2 消息对象）。"""
    last_user_idx = next(
        (i for i in range(len(history) - 1, -1, -1) if isinstance(history[i], UserMessage)), None
    )
    if last_user_idx is None:
        return GuardrailDecision(False, "No customer message in the conversation yet.")
    user_text = history[last_user_idx].content or ""
    if not is_affirmative(user_text):
        return GuardrailDecision(
            False,
            "The customer's latest message is not an explicit confirmation "
            f"(latest message: {user_text[:160]!r}).",
        )
    summary_idx = next(
        (i for i in range(last_user_idx - 1, -1, -1) if _is_text_to_user(history[i])), None
    )
    if summary_idx is None:
        return GuardrailDecision(False, "You have not described this action to the customer yet.")
    summary = history[summary_idx].content or ""
    missing = [x for x in required_identifiers(tool_name, args) if _norm(x) not in _norm(summary)]
    if missing:
        return GuardrailDecision(
            False,
            "Your last message to the customer (the one they replied 'yes' to) did not mention "
            f"{missing}, so the confirmation does not cover this action.",
        )
    return GuardrailDecision(True, "confirmed", confirmation_text=user_text, summary_text=summary)
