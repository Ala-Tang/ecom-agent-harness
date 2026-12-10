[English](README.md) | **中文**

# ecom-agent-harness：在 τ²-bench retail 上评测的电商客服 Agent Harness

给一个 LLM 客服 agent 套上一层可度量的 **harness**（工具管理、写操作确认护栏、上下文压缩、trace），
接入 [τ²-bench](https://github.com/sierra-research/tau2-bench)（Sierra Research，MIT 许可）的 retail（电商零售）域，
用同一个模型 `claude-haiku-5-5`、同一个用户模拟器，与 τ²-bench 自带的基线 agent 做对比和消融。

**一句话结论**：在 29 个任务 × 4 次试验上，harness 和基线的成功率没有统计上可区分的差别
（pass^1 0.741 对 0.759，配对差值 95% CI [-0.11, +0.09]）。harness 可以确定的作用是**把"没经用户确认就执行写操作"的次数降到 0**
（基线 167 次写操作里有 5 次、关掉护栏的消融 162 次里有 8 次）。

**跨模型对比**（后补的 6 次运行，见 5.1）：把**用户模拟器**从 Haiku 5.5 换成 Sonnet 5.5，基线成功率提高 13 到 18 个点（两个配对 95% CI 都不含 0）；
把 **agent** 换成 Sonnet 5.5，成功率没有可测出的变化。在 agent × 用户模拟器的四种组合里，harness 和基线的成功率都没有统计上可区分的差别；
基线都出现了未经确认的写操作，harness 一次都没有（合计 688 次里 22 次，对 688 次里 0 次）。这些结论只针对这个任务子集和这两个模型。

---

## 1. 它是什么

- **τ²-bench retail 域**：模拟电商客服。agent 有 16 个工具（查用户、查订单、查商品、取消/修改/退货/换货、改地址、转人工），
  必须遵守一份客服政策（先验证身份、写操作前列出细节并拿到用户明确的 yes、每单只能改一次……）。
  另一个 LLM 扮演顾客，按任务剧本提需求。对话结束后，τ²-bench 把数据库终态和"参考答案"的终态做哈希比对，一致才算成功。
- **本项目**：自己写的 `HarnessAgent`（`src/ecom_harness/agent.py`），通过 τ²-bench 文档里的 agent 接口
  （`HalfDuplexAgent` + 工厂函数 + `registry.register_agent_factory`）接入，不修改 τ²-bench 源码。
  系统提示与基线 `LLMAgent` **逐字相同**，所以对比只差 harness 这一层。

## 2. Harness 架构

```
用户/工具消息
   │
   ▼
[接收] 写 trace；环境返回的工具报错 → 结构化 JSON（TOOL_EXECUTION_ERROR + 处理建议）
   │
   ▼
[上下文管理] 估算 token；超预算 → 早期对话换成"结构化工作记忆"，近期消息保留原文
   │
   ▼
LLM 调用（瞬时错误：指数退避重试，最多 4 次；其他错误直接抛出）
   │
   ▼
[工具调用检查] schema 校验 → 调用预算 → 死循环检测 → 写操作确认护栏
   ├── 全部放行 → 交给 τ²-bench 环境执行
   └── 有拦截 → 不执行；把结构化拦截原因当作"工具结果"喂回模型，回合内重试；
                重试用尽 → tool_choice="none" 强制模型用文字回复用户
```

| 组件 | 文件 / 函数 | 做什么 |
|---|---|---|
| 配置 | `config.py` `HarnessConfig` | 所有阈值：工具预算 30、同一调用最多 3 次、回合内最多拦截重试 4 次、上下文预算 2500 估算 token、保留最近 8 条、API 重试 4 次 |
| 工具管理 | `tool_policy.py` `ToolCallPolicy.check/record`、`structure_tool_error` | 未知工具/缺参数/多余参数拦截；调用预算；死循环（和上一次调用完全相同且中间用户没说话，或同一调用累计超过上限）；工具报错结构化 |
| 人在回路护栏 | `guardrail.py` `check_write_confirmation` | 7 个写工具（来自 τ²-bench 中标记为 WRITE 的工具）执行前：用户最近一条消息必须是明确肯定（yes/confirm/go ahead…，排除 no/wait/not sure…）；且 agent 在这之前发给用户的最后一条消息必须提到这次操作的订单号（改地址还要提到邮编）。否则拦截并记录 |
| 上下文管理 / 记忆 | `memory.py` `maybe_compress`、`build_memory_summary`、`choose_cut` | 从工具结果里**确定性抽取**摘要：身份是否已验证、user_id、支付方式、出现过的订单（状态/商品/item_id/物流单号）、查过的商品可选款式、已执行的写操作、被拦的操作、用户每句诉求原文、待确认动作。不再额外调 LLM 做总结；切分点总落在用户消息上，不会拆开 tool_call 和 tool_result；每次从完整历史重建摘要，不会出现"摘要的摘要"越摘越失真 |
| Trace | `trace.py` `TraceWriter` | 每个对话一个 JSONL：session_start/end、user_message、llm_call（token、缓存读写、延迟、估算提示长度）、tool_call、tool_result、block、guardrail_pass、compression（前后 token、摘要全文）、api_retry、forced_text |
| 成本 | `pricing.py` | 按 API 返回的真实 usage 计算（区分缓存读写） |

另外，每条返回给 τ²-bench 的消息的 `raw_data["harness"]` 里附带本回合所有 LLM 调用的 usage（包括被拦截后重试的调用）和累计统计，
所以 `results.json` 自身就能算出 harness 的完整成本。

## 3. 怎么运行

```bash
# 1) 依赖（τ²-bench 以路径依赖方式安装，位于 vendor/，不在 git 里）
git clone --depth 1 https://github.com/sierra-research/tau2-bench vendor/tau2-bench
uv sync

# 2) 离线测试（不联网、不调 API）
uv run pytest -q

# 3) 评测（需要 .env 里的 ANTHROPIC_API_KEY；Windows 下建议加 PYTHONUTF8=1）
uv run --env-file .env python scripts/run_eval.py --variant baseline --run-name main_baseline --subset --trials 4
uv run --env-file .env python scripts/run_eval.py --variant harness  --run-name main_harness  --subset --trials 4
#   消融：--variant harness_noguard / harness_nocompress
#   跨模型：加 --agent-model anthropic/claude-sonnet-5-5 和/或 --user-model anthropic/claude-sonnet-5-5

# 4) 汇总与审计（离线）
uv run python scripts/analyze.py baseline=runs/main_baseline harness=runs/main_harness \
    harness_noguard=runs/abl_noguard harness_nocompress=runs/abl_nocompress
uv run python scripts/policy_audit.py baseline=runs/main_baseline harness=runs/main_harness ...
uv run python scripts/dump_failures.py runs/main_harness 15
#   这两个脚本都可以加 --out results/<名字>，把结果写到 results/ 以外的目录
uv run python scripts/cross_model.py    # 8 次运行的 2×2 汇总 -> results/cross_model.md
```

运行结果写在 `runs/<run-name>/results.json`（τ²-bench 原生格式，支持断点续跑，已完成的仿真不会重跑）
和 `runs/<run-name>/traces/*.jsonl`。`runs/` 约 133 MB，不进 git；汇总放在 `results/`。

## 4. 实验设置

- 模型：agent 和用户模拟器都是 `anthropic/claude-haiku-5-5`（经 LiteLLM）。关闭 thinking；不传 temperature（Haiku 5.5 不接受非默认采样参数，所以每次运行有随机性）；
  用 LiteLLM 的 `cache_control_injection_points` 开启 Anthropic 提示缓存（系统提示 + 最后一条消息）。两边参数完全相同（`src/ecom_harness/__init__.py`）。
- 任务：retail 官方 **test 划分**里所有**不含 NL 断言**的任务，共 29 个（`src/ecom_harness/tasks.py`）。这些任务的 reward 只看数据库终态，
  不需要 LLM 评委（τ²-bench 默认的 NL 断言评委是 OpenAI 模型，本项目没有用）。communicate 检查不在这些任务的 reward_basis 里，且显式设为子串匹配，整个评测没有调用任何非 Anthropic 模型。
- 每个变体 29 任务 × 4 次试验 = 116 次仿真；4 个变体共 464 次。
- pass^k 用 τ²-bench 官方公式：每个任务 C(成功数, k)/C(试验数, k)，再对任务取平均。95% CI 是按任务的 bootstrap（10000 次）；与基线的差值按任务配对。
- 跨模型对比（5.1）：同样 29 个任务 × 4 次试验，基线和完整 harness 各一组，把 agent 和/或用户模拟器换成 `anthropic/claude-sonnet-5-5`
  （多跑 6 次运行，共 696 次仿真）。Sonnet 5.5 不接受 `thinking: {"type": "disabled"}`，用的是 `{"type": "between_tools"}`，即它的"不做扩展思考"设置；
  effort 用各模型的 API 默认值（Haiku 5.5 是 `medium`，Sonnet 5.5 是 `high`）。其余设置不变。这 6 次运行用的是第 6 节所说护栏修复之后的代码。

## 5. 结果

完整表格见 `results/report.md`，逐次仿真数据见 `results/summary.json`。

| 变体 | 成功率 / pass^1 [95% CI] | pass^2 [95% CI] | pass^4 | 平均用户轮数 | 平均工具调用 | 平均 agent LLM 调用 | 平均成本/仿真 |
|---|---|---|---|---|---|---|---|
| baseline（τ²-bench LLMAgent） | 0.759 [0.63, 0.87] | 0.661 [0.50, 0.81] | 0.586 | 7.5 | 7.7 | 11.9 | $0.0033 |
| **harness（完整）** | 0.741 [0.62, 0.85] | 0.626 [0.47, 0.77] | 0.517 | 7.2 | 7.7 | 11.7 | $0.0036 |
| harness 去掉护栏 | 0.759 [0.65, 0.86] | 0.632 [0.48, 0.78] | 0.517 | 7.2 | 7.7 | 11.6 | $0.0036 |
| harness 去掉压缩 | 0.716 [0.60, 0.82] | 0.563 [0.42, 0.71] | 0.414 | 7.4 | 7.6 | 11.8 | $0.0032 |

与基线的配对差值（pass^1）：harness −0.017 [−0.11, +0.09]；去护栏 +0.000 [−0.09, +0.09]；去压缩 −0.043 [−0.14, +0.05]。
**所有差值的 CI 都跨过 0，这组数据不能说明 harness 或任一组件提升/降低了成功率。**

harness 机制实际触发情况（每个变体 116 次仿真）：

| 变体 | 护栏拦截 | 有拦截的仿真 | 压缩次数 | 有压缩的仿真 | 死循环 / 预算 / 参数校验拦截 | API 重试 |
|---|---|---|---|---|---|---|
| harness | 7 | 6 | 142 | 72 | 0 / 0 / 0 | 0 |
| harness 去掉护栏 | – | – | 140 | 71 | 0 / 0 / 0 | 0 |
| harness 去掉压缩 | 12 | 11 | – | – | 0 / 0 / 0 | 0 |

**政策合规审计**（`scripts/policy_audit.py`，用护栏的规则离线回放已保存的轨迹，看实际执行的写操作之前有没有确认）：

| 变体 | 写操作次数 | 未经确认就执行 | 涉及仿真（其中失败） |
|---|---|---|---|
| baseline | 167 | 5 | 4（2） |
| harness | 160 | **0** | 0 |
| harness 去掉护栏 | 162 | 8 | 8（1） |
| harness 去掉压缩 | 164 | **0** | 0 |

这个规则比 τ²-bench 的评分严格（要求摘要里出现订单号），所以"未经确认"不等于任务失败：
基线有 4 次仿真出现了未确认写操作，其中 2 次在 τ²-bench 里仍然算成功。护栏的价值体现在合规上，不体现在 τ²-bench 分数上。

**token 与成本**：464 次正式仿真共约 5620 万输入 token（其中 agent 侧约 4600 万是缓存读）、105 万输出 token，
估算 **$1.59**；加上 3 次冒烟运行（$0.016），总计约 **$1.61**，远低于 8 美元预算。
单次仿真实测约 $0.003（基线 $0.0033、harness $0.0036）。之所以这么便宜，是提示缓存命中率高：agent 输入 token 约 93% 是缓存读。
价格按 Haiku 5.5 官方价：输入 $0.10/M、输出 $0.50/M（≤100K token 档），缓存写按 1.25×、缓存读按 0.1× 的通用倍率估算，以 Anthropic 账单为准。

**失败分析**（`results/failure_analysis.md`）：人工读了 harness 14 个失败任务各一条轨迹。8 条主要是用户模拟器偏离剧本或出错；
6 条是 agent 的问题：没利用其他订单里已有的地址（2）、过早转人工导致已确认请求没执行（2）、同一订单先退货后换货违反"每单只能改一次"（1）、对身份验证政策理解过严（1）。
这 14 条里没有找到由 harness 机制直接导致的失败；评测中发现并修复了一个护栏误拦（见下）。

### 5.1 跨模型对比：成功率跟着用户模拟器的模型变，不跟着 agent 的模型变

上面的结果两边都是 Haiku 5.5。为了看这些结论能推多远，把 agent 和/或用户模拟器换成 Sonnet 5.5，把基线和完整 harness 各重跑了一遍。
完整表格见 `results/cross_model.md`（由 `scripts/cross_model.py` 生成）；每种组合各自的报告在 `results/agent_<模型>_user_<模型>/`。

116 次仿真里的成功次数，以及同一条件下 harness 与基线的配对差值：

| agent | 用户模拟器 | 基线 | harness（完整） | harness − 基线，pass^1 [95% CI] |
|---|---|---|---|---|
| Haiku 5.5 | Haiku 5.5 | 88（0.759） | 86（0.741） | −0.017 [−0.11, +0.09] |
| Sonnet 5.5 | Haiku 5.5 | 87（0.750） | 87（0.750） | +0.000 [−0.09, +0.09] |
| Haiku 5.5 | Sonnet 5.5 | 103（0.888） | 107（0.922） | +0.034 [−0.01, +0.09] |
| Sonnet 5.5 | Sonnet 5.5 | 108（0.931） | 106（0.914） | −0.017 [−0.06, +0.02] |

- **把用户模拟器从 Haiku 5.5 换成 Sonnet 5.5**：基线 pass^1 在 agent 为 Haiku 时 +0.129 [+0.02, +0.25]，agent 为 Sonnet 时 +0.181 [+0.08, +0.29]
  （harness 变体是 +0.181 [+0.09, +0.28] 和 +0.164 [+0.07, +0.27]）。四个 CI 都不含 0。任务 5 从 16 次仿真成功 2 次变成 16 次全部成功。
- **把 agent 从 Haiku 5.5 换成 Sonnet 5.5**：用户模拟器为 Haiku 时 −0.009 [−0.12, +0.10]，为 Sonnet 时 +0.043 [−0.02, +0.11]
  （harness 变体是 +0.009 [−0.09, +0.11] 和 −0.009 [−0.06, +0.03]）。每个 CI 都跨过 0。任务 64 在 8 次运行的 32 次仿真里全部失败。
- **harness 对基线**：四种条件下都测不出差别。用户模拟器是 Sonnet 时 CI 窄了大约一半（成功率更接近上限，同一任务的 4 次试验结果也更一致）。

写操作确认，用上面同一套离线回放规则审计：

| agent | 用户模拟器 | 基线：写操作 | 基线：未经确认 | harness：写操作 | harness：未经确认 | 护栏拦截 |
|---|---|---|---|---|---|---|
| Haiku 5.5 | Haiku 5.5 | 167 | 5 | 160 | **0** | 7 |
| Sonnet 5.5 | Haiku 5.5 | 170 | 8 | 173 | **0** | 8 |
| Haiku 5.5 | Sonnet 5.5 | 172 | 3 | 175 | **0** | 6 |
| Sonnet 5.5 | Sonnet 5.5 | 179 | 6 | 180 | **0** | 9 |
| 合计 | | 688 | 22 | 688 | **0** | 30 |

更强的 agent 模型并没有消除未经确认的写操作（次数太少，说不了它让这种情况变多还是变少）。30 次拦截落在 28 次仿真里，其中 24 次最后仍然成功。
后补的 6 次运行里有 3 次"被拦过又失败"的仿真，轨迹都读过：一次是 agent 拒绝了任务期望的退款方式，一次是 agent 先提交退货、之后换货被系统拒绝，
一次是 Haiku 用户模拟器不肯在对话里报新地址。这三次里护栏只是让 agent 把订单号复述一遍、重新确认。

**成本**：后补的 6 次运行估算 **$25.15**（Sonnet 5.5 按输入 $2/M、输出 $10/M、缓存写 $2.50/M、缓存读 $0.10/M）。Sonnet 5.5 当 agent 时每次仿真 $0.038 到 $0.053，
Haiku 5.5 是 $0.0025 到 $0.0031，约 15 到 17 倍，成功率没有可测出的变化。在 Sonnet 5.5 上，完整 harness 的 agent 侧成本比基线高 26% 到 32%，主要来自压缩带来的额外缓存写入。

## 6. 局限（请照实看待这些数字）

- **只有两个模型，同一个家族**：主实验两边都是 Haiku 5.5，跨模型对比只加了 Sonnet 5.5；全程关闭思考，两个模型的默认 effort 也不同。
  两个模型同属一个家族，不能排除"自己和自己对话"的偏差；没有测其他厂商的模型。
- **任务子集小**：29 个任务（retail test 划分中不含 NL 断言的全部任务），每个 4 次试验；CI 很宽，±0.05 量级的差别测不出来。
  τ²-bench 2.0 的英文 retail 与 1.x 不同，分数不能和排行榜直接比较。
- **用户模拟器噪声大**：读过的失败里一半以上主要是模拟器没按剧本走，同一任务 4 次试验结果经常不一样。
  5.1 给了一个数字：同一个 Haiku agent，用户模拟器换成 Sonnet 5.5 后成功率从 0.759 到 0.888。Sonnet 模拟器的轨迹没有系统地读过，
  所以不能排除它只是更配合、信息给得更全，而不是更贴近剧本；reward 仍然只看数据库终态。
- **压缩预算是人为调小的**（2500 估算 token）：Haiku 5.5 有 1M 上下文，retail 对话不需要压缩。压缩还会让提示缓存失效，在这里反而让 agent 成本涨了约 19%（$0.0026→$0.0031）。
- **死循环检测、预算、参数校验、API 重试在真实运行里 0 次触发**，它们的正确性只由离线单测保证，没有数据说明它们提升了效果。
- **护栏规则是启发式的**（关键词识别"yes"、要求摘要里出现订单号），会有误拦和漏拦。评测中就发现了一次误拦：用户说 `"No longer needed." Yes, cancel it.`，
  句首的 "No" 被当成否定。**本文所有成功率数字来自修复前的代码**；修复和回归测试在评测后加入，`policy_audit` 的离线回放用的是修复后的规则。
- 成本是按公开价目和 API 返回的 token 数估算的，不是账单。

## 7. 目录

```
src/ecom_harness/   agent.py  guardrail.py  tool_policy.py  memory.py  trace.py  pricing.py  config.py  tasks.py
scripts/            run_eval.py  analyze.py  policy_audit.py  dump_failures.py  cross_model.py
tests/              离线单测（假 LLM、假工具），47 个
results/            report.md  summary.json  policy_audit.json  failure_analysis.md
                    cross_model.md  cross_model.json  agent_<模型>_user_<模型>/（跨模型对比）
vendor/tau2-bench   第三方代码（浅克隆，约 1.1 GB，不进 git）
runs/               原始仿真结果与 trace（不进 git）
```

τ²-bench 版权归 Sierra Research，MIT 许可。本项目只通过其公开的 agent 接口和 Python API 调用它，没有修改其代码。
