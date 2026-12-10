**English** | [中文](README_zh.md)

# ecom-agent-harness: an e-commerce customer service agent harness, evaluated on τ²-bench retail

This project wraps an LLM customer service agent in a measurable **harness** (tool management, a confirmation guardrail on write actions, context compression, trace).
It plugs into the retail (e-commerce) domain of [τ²-bench](https://github.com/sierra-research/tau2-bench) (Sierra Research, MIT license),
and compares the harness against τ²-bench's built-in baseline agent, with ablations, using the same model `claude-haiku-5-5` and the same user simulator.

**Bottom line**: on 29 tasks × 4 trials, the success rates of the harness and the baseline are not statistically distinguishable
(pass^1 0.741 vs 0.759, paired difference 95% CI [-0.11, +0.09]). The one effect the harness clearly has is that it **brings the number of write actions executed without user confirmation down to 0**
(5 of 167 write actions in the baseline, 8 of 162 in the ablation with the guardrail turned off).

**Cross-model check** (6 more runs, section 5.1): switching the *user simulator* from Haiku 5.5 to Sonnet 5.5 raises the baseline success rate by 13 to 18 points (both paired 95% CIs exclude 0),
while switching the *agent* does not change it measurably. In all four agent × user-simulator combinations the harness and the baseline stay statistically indistinguishable on success rate,
and the baseline executes write actions without confirmation where the harness executes none (22 of 688 vs 0 of 688 in total). These conclusions hold for this task subset and these two models.

---

## 1. What it is

- **τ²-bench retail domain**: simulated e-commerce customer service. The agent has 16 tools (look up user, look up order, look up product, cancel/modify/return/exchange, change address, transfer to a human).
  It must follow a customer service policy (verify identity first; before a write action, list the details and get an explicit yes from the user; each order can be modified only once; and so on).
  Another LLM plays the customer and makes requests according to a task script. When the conversation ends, τ²-bench hashes the final database state and compares it with the final state of the reference solution. The task succeeds only if they match.
- **This project**: my own `HarnessAgent` (`src/ecom_harness/agent.py`). It connects through the agent interface described in the τ²-bench docs
  (`HalfDuplexAgent` + a factory function + `registry.register_agent_factory`), without modifying τ²-bench source code.
  The system prompt is **word-for-word identical** to the baseline `LLMAgent`, so the only difference in the comparison is the harness layer.

## 2. Harness architecture

```
User / tool message
   │
   ▼
[Receive] write trace; tool errors returned by the environment → structured JSON (TOOL_EXECUTION_ERROR + suggested handling)
   │
   ▼
[Context management] estimate tokens; over budget → replace early conversation with "structured working memory", keep recent messages verbatim
   │
   ▼
LLM call (transient errors: exponential backoff retry, up to 4 times; other errors are raised directly)
   │
   ▼
[Tool call checks] schema validation → call budget → infinite loop detection → write confirmation guardrail
   ├── all pass → hand to the τ²-bench environment for execution
   └── any blocked → not executed; the structured block reason is fed back to the model as the "tool result", retry within the same turn;
                retries exhausted → tool_choice="none" forces the model to reply to the user in text
```

| Component | File / function | What it does |
|---|---|---|
| Config | `config.py` `HarnessConfig` | All thresholds: tool budget 30, the same call at most 3 times, at most 4 block-and-retry rounds per turn, context budget 2500 estimated tokens, keep the last 8 messages, 4 API retries |
| Tool management | `tool_policy.py` `ToolCallPolicy.check/record`, `structure_tool_error` | Blocks unknown tools, missing arguments and extra arguments; call budget; infinite loops (a call identical to the previous one with no user message in between, or the same call exceeding the cumulative limit); structures tool errors |
| Human-in-the-loop guardrail | `guardrail.py` `check_write_confirmation` | Before any of the 7 write tools (the tools marked WRITE in τ²-bench) runs: the user's latest message must be a clear affirmative (yes/confirm/go ahead…, excluding no/wait/not sure…); and the last message the agent sent the user before that must mention the order ID of this action (for an address change, also the zip code). Otherwise the call is blocked and logged |
| Context management / memory | `memory.py` `maybe_compress`, `build_memory_summary`, `choose_cut` | **Deterministically extracts** a summary from tool results: whether identity is verified, user_id, payment methods, orders seen (status/items/item_id/tracking number), available variants of products looked up, write actions executed, blocked actions, the verbatim text of each user request, and pending actions awaiting confirmation. No extra LLM call is made for summarization. The cut point always falls on a user message, so a tool_call is never separated from its tool_result. The summary is rebuilt from the full history every time, so there is no "summary of a summary" that drifts further from the original |
| Trace | `trace.py` `TraceWriter` | One JSONL per conversation: session_start/end, user_message, llm_call (tokens, cache reads/writes, latency, estimated prompt length), tool_call, tool_result, block, guardrail_pass, compression (tokens before/after, full summary text), api_retry, forced_text |
| Cost | `pricing.py` | Computed from the actual usage returned by the API (cache reads and writes counted separately) |

In addition, every message returned to τ²-bench carries, in `raw_data["harness"]`, the usage of all LLM calls in that turn (including retries after a block) plus running totals,
so the full cost of the harness can be computed from `results.json` alone.

## 3. How to run

```bash
# 1) Dependencies (τ²-bench is installed as a path dependency under vendor/, not in git)
git clone --depth 1 https://github.com/sierra-research/tau2-bench vendor/tau2-bench
uv sync

# 2) Offline tests (no network, no API calls)
uv run pytest -q

# 3) Evaluation (needs ANTHROPIC_API_KEY in .env; on Windows, PYTHONUTF8=1 is recommended)
uv run --env-file .env python scripts/run_eval.py --variant baseline --run-name main_baseline --subset --trials 4
uv run --env-file .env python scripts/run_eval.py --variant harness  --run-name main_harness  --subset --trials 4
#   Ablations: --variant harness_noguard / harness_nocompress
#   Cross-model: add --agent-model anthropic/claude-sonnet-5-5 and/or --user-model anthropic/claude-sonnet-5-5

# 4) Aggregation and audit (offline)
uv run python scripts/analyze.py baseline=runs/main_baseline harness=runs/main_harness \
    harness_noguard=runs/abl_noguard harness_nocompress=runs/abl_nocompress
uv run python scripts/policy_audit.py baseline=runs/main_baseline harness=runs/main_harness ...
uv run python scripts/dump_failures.py runs/main_harness 15
#   Both scripts take --out results/<name> to write somewhere other than results/
uv run python scripts/cross_model.py    # 2×2 summary of the 8 runs -> results/cross_model.md
```

Run outputs go to `runs/<run-name>/results.json` (native τ²-bench format; supports resuming, completed simulations are not rerun)
and `runs/<run-name>/traces/*.jsonl`. `runs/` is about 133 MB and is not in git; the aggregated results are in `results/`.

## 4. Experimental setup

- Model: both the agent and the user simulator are `anthropic/claude-haiku-5-5` (via LiteLLM). Thinking is off. Temperature is not passed (Haiku 5.5 does not accept non-default sampling parameters, so every run is random).
  Anthropic prompt caching is enabled with LiteLLM's `cache_control_injection_points` (system prompt + last message). Both sides use identical parameters (`src/ecom_harness/__init__.py`).
- Tasks: all tasks in the official retail **test split** that have **no NL assertions**, 29 in total (`src/ecom_harness/tasks.py`). The reward for these tasks depends only on the final database state
  and needs no LLM judge (τ²-bench's default NL assertion judge is an OpenAI model, which this project does not use). The communicate check is not in these tasks' reward_basis and is explicitly set to substring matching. No non-Anthropic model is called anywhere in the evaluation.
- Each variant: 29 tasks × 4 trials = 116 simulations; 464 in total across 4 variants.
- pass^k uses the official τ²-bench formula: C(successes, k)/C(trials, k) per task, averaged over tasks. The 95% CI is a per-task bootstrap (10000 resamples). Differences from the baseline are paired by task.
- Cross-model check (section 5.1): the same 29 tasks × 4 trials, baseline and full harness, with the agent and/or the user simulator switched to `anthropic/claude-sonnet-5-5`
  (6 extra runs, 696 simulations). Sonnet 5.5 rejects `thinking: {"type": "disabled"}`, so it runs with `{"type": "between_tools"}`, its setting for no extended thinking.
  Effort is left at each model's API default (Haiku 5.5 `medium`, Sonnet 5.5 `high`). Everything else is unchanged. These 6 runs use the code after the guardrail fix described in section 6.

## 5. Results

Full tables are in `results/report.md`; per-simulation data is in `results/summary.json`.

| Variant | Success rate / pass^1 [95% CI] | pass^2 [95% CI] | pass^4 | Avg user turns | Avg tool calls | Avg agent LLM calls | Avg cost / simulation |
|---|---|---|---|---|---|---|---|
| baseline (τ²-bench LLMAgent) | 0.759 [0.63, 0.87] | 0.661 [0.50, 0.81] | 0.586 | 7.5 | 7.7 | 11.9 | $0.0033 |
| **harness (full)** | 0.741 [0.62, 0.85] | 0.626 [0.47, 0.77] | 0.517 | 7.2 | 7.7 | 11.7 | $0.0036 |
| harness without guardrail | 0.759 [0.65, 0.86] | 0.632 [0.48, 0.78] | 0.517 | 7.2 | 7.7 | 11.6 | $0.0036 |
| harness without compression | 0.716 [0.60, 0.82] | 0.563 [0.42, 0.71] | 0.414 | 7.4 | 7.6 | 11.8 | $0.0032 |

Paired difference from the baseline (pass^1): harness −0.017 [−0.11, +0.09]; without guardrail +0.000 [−0.09, +0.09]; without compression −0.043 [−0.14, +0.05].
**Every CI crosses 0. This data does not show that the harness, or any of its components, raises or lowers the success rate.**

How often the harness mechanisms actually fired (116 simulations per variant):

| Variant | Guardrail blocks | Simulations with a block | Compressions | Simulations with compression | Loop / budget / argument validation blocks | API retries |
|---|---|---|---|---|---|---|
| harness | 7 | 6 | 142 | 72 | 0 / 0 / 0 | 0 |
| harness without guardrail | – | – | 140 | 71 | 0 / 0 / 0 | 0 |
| harness without compression | 12 | 11 | – | – | 0 / 0 / 0 | 0 |

**Policy compliance audit** (`scripts/policy_audit.py` replays the saved trajectories offline with the guardrail's rules, and checks whether each write action that actually ran was confirmed first):

| Variant | Write actions | Executed without confirmation | Simulations affected (of which failed) |
|---|---|---|---|
| baseline | 167 | 5 | 4 (2) |
| harness | 160 | **0** | 0 |
| harness without guardrail | 162 | 8 | 8 (1) |
| harness without compression | 164 | **0** | 0 |

This rule is stricter than τ²-bench's scoring (it requires the order ID to appear in the agent's summary), so "without confirmation" does not mean the task failed:
in the baseline, 4 simulations had an unconfirmed write action, and 2 of them still count as successes in τ²-bench. The guardrail's value shows up in compliance, not in the τ²-bench score.

**Tokens and cost**: the 464 main simulations used about 56.2M input tokens (of which about 46M on the agent side were cache reads) and 1.05M output tokens,
an estimated **$1.59**. Adding 3 smoke runs ($0.016), the total is about **$1.61**, well under the $8 budget.
A single simulation measured about $0.003 (baseline $0.0033, harness $0.0036). It is this cheap because the prompt cache hit rate is high: about 93% of agent input tokens are cache reads.
Prices use the official Haiku 5.5 rates: input $0.10/M, output $0.50/M (≤100K token tier). Cache writes are estimated at the usual 1.25× multiplier and cache reads at 0.1×. The Anthropic bill is the authority.

**Failure analysis** (`results/failure_analysis.md`): I manually read one trajectory from each of the harness's 14 failed tasks. In 8, the main cause was the user simulator going off script or making mistakes.
6 were agent problems: not using an address already present in another order (2), transferring to a human too early so a confirmed request was never executed (2), returning and then exchanging on the same order, which violates "each order can be modified only once" (1), and reading the identity verification policy too strictly (1).
None of these 14 failures was found to be directly caused by a harness mechanism. One false block by the guardrail was found and fixed during evaluation (see below).

### 5.1 Cross-model check: the user simulator's model matters, the agent's does not

Everything above uses Haiku 5.5 on both sides. To see how far that carries, the baseline and the full harness were rerun with the agent and/or the user simulator switched to Sonnet 5.5.
Full tables are in `results/cross_model.md` (generated by `scripts/cross_model.py`); per-condition reports are in `results/agent_<model>_user_<model>/`.

Successes out of 116 simulations, and the paired difference between the harness and the baseline under the same condition:

| Agent | User simulator | Baseline | Harness (full) | Harness − baseline, pass^1 [95% CI] |
|---|---|---|---|---|
| Haiku 5.5 | Haiku 5.5 | 88 (0.759) | 86 (0.741) | −0.017 [−0.11, +0.09] |
| Sonnet 5.5 | Haiku 5.5 | 87 (0.750) | 87 (0.750) | +0.000 [−0.09, +0.09] |
| Haiku 5.5 | Sonnet 5.5 | 103 (0.888) | 107 (0.922) | +0.034 [−0.01, +0.09] |
| Sonnet 5.5 | Sonnet 5.5 | 108 (0.931) | 106 (0.914) | −0.017 [−0.06, +0.02] |

- **Switching the user simulator from Haiku 5.5 to Sonnet 5.5** raises baseline pass^1 by +0.129 [+0.02, +0.25] with a Haiku agent and +0.181 [+0.08, +0.29] with a Sonnet agent
  (harness variant: +0.181 [+0.09, +0.28] and +0.164 [+0.07, +0.27]). All four CIs exclude 0. Task 5 goes from 2 successes in 16 simulations to 16 in 16.
- **Switching the agent from Haiku 5.5 to Sonnet 5.5** gives −0.009 [−0.12, +0.10] with a Haiku user simulator and +0.043 [−0.02, +0.11] with a Sonnet one
  (harness variant: +0.009 [−0.09, +0.11] and −0.009 [−0.06, +0.03]). Every CI crosses 0. Task 64 fails in all 32 simulations across the 8 runs.
- **Harness vs baseline**: still no detectable difference in any of the four conditions. With a Sonnet user simulator the CIs are about half as wide (success is closer to the ceiling and the 4 trials of a task agree more often).

Write confirmation, audited with the same offline replay as above:

| Agent | User simulator | Baseline: write actions | Baseline: without confirmation | Harness: write actions | Harness: without confirmation | Guardrail blocks |
|---|---|---|---|---|---|---|
| Haiku 5.5 | Haiku 5.5 | 167 | 5 | 160 | **0** | 7 |
| Sonnet 5.5 | Haiku 5.5 | 170 | 8 | 173 | **0** | 8 |
| Haiku 5.5 | Sonnet 5.5 | 172 | 3 | 175 | **0** | 6 |
| Sonnet 5.5 | Sonnet 5.5 | 179 | 6 | 180 | **0** | 9 |
| Total | | 688 | 22 | 688 | **0** | 30 |

A stronger agent model does not remove unconfirmed writes (the counts are too small to say whether it makes them more or less frequent). The 30 blocks fell in 28 simulations, of which 24 still succeeded.
The 3 blocked simulations that failed in the 6 new runs were read: the agent refused a refund method the task expects, the agent submitted a return first and the exchange was then rejected,
and the Haiku user simulator declined to give the new address in chat. In each, the block only made the agent restate the order ID and ask again.

**Cost**: the 6 extra runs are an estimated **$25.15** (Sonnet 5.5 at $2/M input, $10/M output, $2.50/M cache writes, $0.10/M cache reads). As the agent, Sonnet 5.5 costs $0.038 to $0.053 per simulation
against $0.0025 to $0.0031 for Haiku 5.5, about 15 to 17 times as much, with no measurable change in success rate. On Sonnet 5.5 the full harness costs 26% to 32% more per simulation than the baseline on the agent side, mostly from the extra cache writes that compression causes.

## 6. Limitations (please read the numbers with these in mind)

- **Only two models, one family**: the main experiment uses Haiku 5.5 on both sides, and the cross-model check adds only Sonnet 5.5. Thinking is off throughout and the two models run at different default effort levels.
  Both models are from the same family, so a "talking to itself" bias cannot be ruled out. No model from another provider was tested.
- **Small task subset**: 29 tasks (all tasks in the retail test split without NL assertions), 4 trials each. The CIs are wide; differences on the order of ±0.05 cannot be detected.
  The English retail domain in τ²-bench 2.0 differs from 1.x, so the scores cannot be compared directly with the leaderboard.
- **The user simulator is noisy**: in more than half of the failures I read, the main cause was the simulator not following the script, and the 4 trials of the same task often give different results.
  Section 5.1 puts a number on it: the same Haiku agent goes from 0.759 to 0.888 when the user simulator is Sonnet 5.5. The Sonnet-simulator trajectories were not read systematically,
  so it is possible that it is simply more forthcoming rather than more faithful to the script; the reward is still the final database state.
- **The compression budget was set artificially low** (2500 estimated tokens): Haiku 5.5 has a 1M context and retail conversations do not need compression. Compression also invalidates the prompt cache, so here it actually raised agent cost by about 19% ($0.0026→$0.0031).
- **Loop detection, budgets, argument validation and API retries fired 0 times in real runs.** Their correctness is covered only by offline unit tests; there is no data showing they improved results.
- **The guardrail rules are heuristic** (keyword matching for "yes", requiring the order ID in the summary), so there will be false blocks and misses. One false block was found during evaluation: the user said `"No longer needed." Yes, cancel it.`,
  and the leading "No" was treated as a refusal. **All success rate numbers in this document come from the code before the fix.** The fix and its regression test were added after evaluation; the offline replay in `policy_audit` uses the fixed rules.
- Costs are estimated from public price lists and the token counts returned by the API, not from a bill.

## 7. Layout

```
src/ecom_harness/   agent.py  guardrail.py  tool_policy.py  memory.py  trace.py  pricing.py  config.py  tasks.py
scripts/            run_eval.py  analyze.py  policy_audit.py  dump_failures.py  cross_model.py
tests/              offline unit tests (fake LLM, fake tools), 47 of them
results/            report.md  summary.json  policy_audit.json  failure_analysis.md
                    cross_model.md  cross_model.json  agent_<model>_user_<model>/ (cross-model check)
vendor/tau2-bench   third-party code (shallow clone, about 1.1 GB, not in git)
runs/               raw simulation results and traces (not in git)
```

τ²-bench is copyright Sierra Research, MIT license. This project only calls it through its public agent interface and Python API, and does not modify its code.
