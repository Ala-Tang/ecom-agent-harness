"""成本估算。价格来源：Anthropic 官方价目（claude-haiku-5-5，提示 ≤100K token 档）：
输入 $0.10 / 百万 token，输出 $0.50 / 百万 token。
缓存按 Anthropic 通用倍率：5 分钟缓存写入 = 1.25 × 输入价，缓存读取 = 0.1 × 输入价。
这是"估算"，以 Anthropic 控制台账单为准。
"""

from __future__ import annotations

INPUT_PER_M = 0.10
OUTPUT_PER_M = 0.50
CACHE_WRITE_PER_M = INPUT_PER_M * 1.25
CACHE_READ_PER_M = INPUT_PER_M * 0.10

# 每百万 token 的美元价格：(输入, 输出, 5 分钟缓存写入, 缓存读取)。
# Sonnet 5.5 用官方公布的数字：输入 2、输出 10、缓存写入 2.50、缓存读取 0.10。
PRICES = {
    "claude-haiku-5-5": (INPUT_PER_M, OUTPUT_PER_M, CACHE_WRITE_PER_M, CACHE_READ_PER_M),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
}
DEFAULT_MODEL = "claude-haiku-5-5"


def usage_cost(
    prompt_tokens: int,
    completion_tokens: int,
    cache_read: int = 0,
    cache_write: int = 0,
    model: str = DEFAULT_MODEL,
) -> float:
    """LiteLLM 的 prompt_tokens 已包含缓存读写部分，这里先扣掉再分别计价。

    model 可以带 "anthropic/" 前缀；没登记价格的模型直接报错，不按别的模型的价格瞎算。
    """
    name = model.split("/")[-1]
    if name not in PRICES:
        raise KeyError(f"pricing.py 里没有 {name} 的价格")
    p_in, p_out, p_write, p_read = PRICES[name]
    uncached = max(0, prompt_tokens - cache_read - cache_write)
    return (
        uncached * p_in
        + cache_write * p_write
        + cache_read * p_read
        + completion_tokens * p_out
    ) / 1e6


def usage_from_raw(raw: dict | None) -> dict:
    """从 τ²-bench 消息的 raw_data（LiteLLM 响应 to_dict）里取 usage。"""
    u = ((raw or {}).get("usage")) or {}
    return {
        "prompt_tokens": u.get("prompt_tokens", 0) or 0,
        "completion_tokens": u.get("completion_tokens", 0) or 0,
        "cache_read": u.get("cache_read_input_tokens", 0) or 0,
        "cache_write": u.get("cache_creation_input_tokens", 0) or 0,
    }
