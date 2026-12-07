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
