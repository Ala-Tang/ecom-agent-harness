"""ecom_harness：在 τ²-bench retail 域上运行的电商客服 agent harness。"""

MODEL = "anthropic/claude-haiku-5-5"

# agent 与用户模拟器共用的 LLM 参数：
# - 关闭 thinking（Haiku 5.5 在默认 effort=medium 下允许 disabled），省 token，两边一致；
# - 不传 temperature（Haiku 5.5 拒绝非默认采样参数），所以每次运行有随机性，这正是 pass^k 要衡量的；
# - 通过 LiteLLM 的 cache_control_injection_points 开启 Anthropic 提示缓存：
#   系统提示（policy）+ 最后一条消息各打一个缓存断点，多轮对话前缀可复用。
LLM_ARGS = {
    "thinking": {"type": "disabled"},
    "max_tokens": 2048,
    "cache_control_injection_points": [
        {"location": "message", "role": "system"},
        {"location": "message", "index": -1},
    ],
}

SONNET = "anthropic/claude-sonnet-5-5"


def llm_args_for(model: str = MODEL) -> dict:
    """跨模型对比时某个模型用的 LLM 参数，agent 和用户模拟器都用它（两边可以是不同模型）。

    各模型"关闭思考"的写法不同，这里只换这一项，其余参数（max_tokens、缓存断点）保持一致；
    effort 都不传，用各模型的 API 默认值（Haiku 5.5 是 medium，Sonnet 5.5 是 high）。
    """
    args = {k: (list(v) if isinstance(v, list) else v) for k, v in LLM_ARGS.items()}
    if model == MODEL:
        return args
    if model == SONNET:
        # Sonnet 5.5 对 {"type": "disabled"} 返回 400；它的"不思考"设置是 between_tools：
        # 不做扩展思考，工具调用之间写的简短说明以 thinking 块返回。
        args["thinking"] = {"type": "between_tools"}
        return args
    raise ValueError(f"还没有为 {model} 配置 LLM 参数（见 ecom_harness/__init__.py）")
