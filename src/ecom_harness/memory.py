"""上下文管理：token 估算 + 把较早的对话压缩成结构化摘要（工作记忆）。

设计要点：
- harness 保留完整历史（给护栏、trace 用），只对"发给模型的视图"做压缩。
- 摘要不是让 LLM 自由发挥地总结，而是从工具调用和结果里确定性地抽取关键约束：
  身份是否已验证、user_id、支付方式、出现过的订单（状态/商品/item_id）、查过的商品可选款式、
  已执行的写操作及结果、被拦截的操作、用户提过的每个诉求原话、待确认的动作。
  这样压缩不会"忘掉"关键事实，也不额外花一次 LLM 调用；行为可单测。
- 保留最近 N 条消息原文；切分点不会把 assistant 的 tool_call 和它的 tool 结果拆开。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

from tau2.data_model.message import AssistantMessage, SystemMessage, ToolMessage, UserMessage

MEMORY_HEADER = (
    "[HARNESS MEMORY] Earlier turns of this conversation were compressed to save context. "
    "Below is a structured record extracted from those turns (tool results are copied, not "
    "paraphrased). Treat it as reliable history. Re-run a lookup tool if you need details that "
    "are not listed here."
)


def estimate_tokens(msg: Any) -> int:
    """粗略估算一条消息的 token 数：约 4 个字符 1 个 token，另加固定开销。
    只用于"是否超预算"的判断，不用于计费（计费用 API 返回的 usage）。"""
    chars = len(getattr(msg, "content", None) or "")
    for tc in getattr(msg, "tool_calls", None) or []:
        chars += len(tc.name) + len(json.dumps(tc.arguments, ensure_ascii=False))
    return chars // 4 + 6


def estimate_total(messages: Sequence[Any]) -> int:
    return sum(estimate_tokens(m) for m in messages)


def _loads(text: str | None) -> Any:
    try:
        return json.loads(text) if text else None
    except (json.JSONDecodeError, TypeError):
        return None


def _short(text: str | None, n: int) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= n else text[: n - 3] + "..."


def _opts(options: dict | None) -> str:
    return ", ".join(f"{k}={v}" for k, v in (options or {}).items())


@dataclass
class CompressionResult:
    cut_index: int  # messages[:cut_index] 被压缩进摘要
    summary: str
    tokens_before: int
    tokens_after: int


def choose_cut(messages: Sequence[Any], keep_recent: int) -> int:
    """确定压缩切分点：保留最后 keep_recent 条，并把切点往前挪到一条用户消息上。
    这样保留部分一定以 user 开头（Anthropic API 要求），也不会出现孤立的 tool 结果
    （tool_result 找不到对应的 tool_use 会直接 400）。"""
    cut = max(0, len(messages) - keep_recent)
    while cut > 0 and not isinstance(messages[cut], UserMessage):
        cut -= 1
    return cut


def build_memory_summary(messages: Sequence[Any]) -> str:
    """从一段完整历史里确定性地抽取结构化摘要。"""
    calls: dict[str, tuple[str, dict]] = {}  # tool_call_id -> (name, args)
    verified_user: str | None = None
    user_profile: list[str] = []
    orders: dict[str, str] = {}
    products: dict[str, str] = {}
    writes: list[str] = []
    blocked: list[str] = []
    requests: list[str] = []
    last_agent_text: str | None = None
    last_write_idx = -1
    last_agent_text_idx = -1

    for idx, m in enumerate(messages):
        if isinstance(m, UserMessage) and m.content:
            requests.append(_short(m.content, 300))
        elif isinstance(m, AssistantMessage):
            for tc in m.tool_calls or []:
                calls[tc.id] = (tc.name, tc.arguments)
            if not m.tool_calls and m.content:
                last_agent_text, last_agent_text_idx = m.content, idx
        elif isinstance(m, ToolMessage):
            name, args = calls.get(m.id, ("?", {}))
            content = m.content or ""
            if "BLOCKED_BY_HARNESS" in content:
                info = _loads(content) or {}
                blocked.append(f"{name}({json.dumps(args, ensure_ascii=False)}) -> blocked: {info.get('reason', '')}")
                continue
            data = _loads(content)
            if name in ("find_user_id_by_email", "find_user_id_by_name_zip") and not m.error:
                verified_user = content.strip().strip('"')
            elif name == "get_user_details" and isinstance(data, dict):
                pms = []
                for pm in (data.get("payment_methods") or {}).values():
                    extra = f" balance={pm['balance']}" if "balance" in pm else ""
                    extra += f" {pm.get('brand', '')} ****{pm['last_four']}" if "last_four" in pm else ""
                    pms.append(f"{pm.get('id')}({pm.get('source')}{extra})")
                addr = data.get("address") or {}
                user_profile = [
                    f"user_id={data.get('user_id')} email={data.get('email')}",
                    f"default address: {_opts(addr)}",
                    f"payment methods: {'; '.join(pms)}",
                    f"orders: {', '.join(data.get('orders') or [])}",
                ]
            elif name == "get_order_details" and isinstance(data, dict):
                items = "; ".join(
                    f"{it.get('name')} item_id={it.get('item_id')} product_id={it.get('product_id')} "
                    f"price={it.get('price')} [{_opts(it.get('options'))}]"
                    for it in data.get("items") or []
                )
                pays = ", ".join(
                    f"{p.get('transaction_type')} {p.get('amount')} via {p.get('payment_method_id')}"
                    for p in data.get("payment_history") or []
                )
                tracking = ", ".join(
                    f"{'/'.join(f.get('tracking_id') or [])} (items {','.join(f.get('item_ids') or [])})"
                    for f in data.get("fulfillments") or []
                )
                orders[str(data.get("order_id"))] = (
                    f"status={data.get('status')} | items: {items} | payments: {pays}"
                    + (f" | tracking: {tracking}" if tracking else "")
                )
            elif name == "get_product_details" and isinstance(data, dict):
                avail = [
                    f"{v.get('item_id')}[{_opts(v.get('options'))}] ${v.get('price')}"
                    for v in (data.get("variants") or {}).values()
                    if v.get("available")
                ]
                products[str(data.get("product_id"))] = (
                    f"{data.get('name')}: available variants: " + "; ".join(avail[:40])
                    + (" ..." if len(avail) > 40 else "")
                )
            elif name and name.startswith(("cancel_", "modify_", "return_", "exchange_")):
                status = "ERROR: " + _short(content, 200) if m.error else "OK"
                if not m.error:
                    last_write_idx = idx
                    if isinstance(data, dict) and data.get("order_id"):
                        orders[str(data["order_id"])] = f"status={data.get('status')} (after {name})"
                writes.append(f"{name}({json.dumps(args, ensure_ascii=False)}) -> {status}")
            elif name == "transfer_to_human_agents":
                writes.append(f"transfer_to_human_agents -> {_short(content, 100)}")

    lines = [MEMORY_HEADER, ""]
    lines.append("## Identity")
    lines.append(
        f"- Verified via lookup tool: user_id={verified_user}" if verified_user
        else "- NOT yet verified (must authenticate via email or name+zip before acting)."
    )
    lines += [f"- {x}" for x in user_profile]
    lines.append("## Orders seen")
    lines += [f"- {oid}: {desc}" for oid, desc in orders.items()] or ["- (none)"]
    lines.append("## Products looked up")
    lines += [f"- product_id={pid} {desc}" for pid, desc in products.items()] or ["- (none)"]
    lines.append("## Write actions already executed (do not repeat)")
    lines += [f"- {w}" for w in writes] or ["- (none)"]
    if blocked:
        lines.append("## Actions blocked by the harness")
        lines += [f"- {b}" for b in blocked]
    lines.append("## Customer messages so far (verbatim, truncated)")
    lines += [f"- {r}" for r in requests] or ["- (none)"]
    if last_agent_text is not None and last_agent_text_idx > last_write_idx:
        lines.append("## Pending: last message the agent sent (may await the customer's confirmation)")
        lines.append(f"- {_short(last_agent_text, 600)}")
    return "\n".join(lines)


def maybe_compress(
    messages: Sequence[Any], compressed_upto: int, budget_tokens: int, keep_recent: int,
    current_summary: str | None,
) -> CompressionResult | None:
    """若"摘要 + 未压缩部分"的估算 token 超预算，就推进切分点并重建摘要；否则返回 None。"""
    visible = list(messages[compressed_upto:])
    summary_tokens = len(current_summary or "") // 4
    before = estimate_total(visible) + summary_tokens
    if before <= budget_tokens:
        return None
    cut = choose_cut(messages, keep_recent)
    if cut <= compressed_upto:
        return None  # 最近 N 条本身就超预算，没有更早的可压了
    summary = build_memory_summary(messages[:cut])
    after = estimate_total(messages[cut:]) + len(summary) // 4
    if after >= before:
        return None  # 摘要反而比被压掉的原文还长，压缩没有意义
    return CompressionResult(cut_index=cut, summary=summary, tokens_before=before, tokens_after=after)


def build_prompt_view(
    system_messages: list[SystemMessage], messages: Sequence[Any], compressed_upto: int,
    summary: str | None,
) -> list[Any]:
    """拼出实际发给模型的消息列表：系统提示 + （摘要）+ 未压缩的近期消息。"""
    view: list[Any] = list(system_messages)
    if summary and compressed_upto > 0:
        view.append(SystemMessage(role="system", content=summary))
    view.extend(messages[compressed_upto:])
    return view
