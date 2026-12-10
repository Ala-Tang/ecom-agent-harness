"""汇总各次运行的结果，生成 results/report.md 和 results/summary.json。

用法：
    uv run python scripts/analyze.py baseline=runs/main_baseline harness=runs/main_harness ...
    uv run python scripts/analyze.py --out results/sonnet baseline=runs/sonnet_baseline harness=runs/sonnet_harness

指标说明：
- success：τ²-bench reward == 1（本子集里 reward 只由数据库终态决定，是 0/1）
- pass^k：τ²-bench 官方公式，对每个任务 C(成功次数, k) / C(试验次数, k)，再对任务取平均
- 95% CI：按任务做 bootstrap（有放回重抽任务 10000 次），差值 CI 是按任务配对的
- 成本：按 pricing.py 里各模型的价格（从 results.json 读这次运行用的模型），用 API 返回的真实 token 数（含缓存读写）计算
"""

from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecom_harness.pricing import usage_cost, usage_from_raw  # noqa: E402

BOOT = 10000


def pass_hat_k(n: int, c: int, k: int) -> float:
    return math.comb(c, k) / math.comb(n, k)


def load_run(run_dir: Path) -> list[dict]:
    data = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    # 成本按这次运行实际用的模型计价（agent 和用户模拟器可以是不同模型）
    agent_model = data["info"]["agent_info"]["llm"]
    user_model = data["info"]["user_info"]["llm"]
    sims = []
    for s in data["simulations"]:
        if s.get("termination_reason") == "infrastructure_error" or not s.get("reward_info"):
            sims.append({"task_id": s["task_id"], "trial": s.get("trial"), "infra_error": True})
            continue
        agent_u = defaultdict(int)
        user_u = defaultdict(int)
        n_user_msgs = n_tool_calls = 0
        stats = {}
        for m in s["messages"]:
            raw = m.get("raw_data") or {}
            if m["role"] == "assistant":
                n_tool_calls += len(m.get("tool_calls") or [])
                h = raw.get("harness")
                if h:  # harness：本回合所有 LLM 调用（含被拦截后重试的调用）
                    for u in h["turn_llm_calls"]:
                        for k, v in u.items():
                            agent_u[k] += v
                    stats = h["cumulative_stats"]
                else:
                    for k, v in usage_from_raw(raw).items():
                        agent_u[k] += v
                    if raw.get("usage"):
                        agent_u["llm_calls"] += 1
            elif m["role"] == "user":
                n_user_msgs += 1
                for k, v in usage_from_raw(raw).items():
                    user_u[k] += v
        a_cost = usage_cost(
            **{k: agent_u[k] for k in ("prompt_tokens", "completion_tokens", "cache_read", "cache_write")},
            model=agent_model,
        )
        u_cost = usage_cost(
            **{k: user_u[k] for k in ("prompt_tokens", "completion_tokens", "cache_read", "cache_write")},
            model=user_model,
        )
        reward = s["reward_info"]["reward"]
        sims.append(
            {
                "task_id": s["task_id"], "trial": s.get("trial"), "infra_error": False,
                "reward": reward, "success": reward >= 1 - 1e-6,
                "termination": s.get("termination_reason"),
                "user_turns": n_user_msgs, "tool_calls": n_tool_calls,
                "agent_llm_calls": stats.get("llm_calls", agent_u.get("llm_calls", 0)),
                "agent_prompt_tokens": agent_u["prompt_tokens"], "agent_completion_tokens": agent_u["completion_tokens"],
                "agent_cache_read": agent_u["cache_read"], "agent_cache_write": agent_u["cache_write"],
                "user_prompt_tokens": user_u["prompt_tokens"], "user_completion_tokens": user_u["completion_tokens"],
                "agent_cost": a_cost, "user_cost": u_cost, "cost": a_cost + u_cost,
                "blocks_guardrail": stats.get("blocks_guardrail", 0), "blocks_loop": stats.get("blocks_loop", 0),
                "blocks_budget": stats.get("blocks_budget", 0), "blocks_invalid": stats.get("blocks_invalid", 0),
                "compressions": stats.get("compressions", 0), "api_retries": stats.get("api_retries", 0),
                "forced_text": stats.get("forced_text", 0),
                "duration_s": s.get("duration"),
            }
        )
    return sims


def by_task(sims: list[dict]) -> dict[str, list[bool]]:
    out: dict[str, list[bool]] = defaultdict(list)
    for s in sims:
        if not s["infra_error"]:
            out[s["task_id"]].append(s["success"])
    return out


def pass_k_per_task(tasks: dict[str, list[bool]], k: int) -> dict[str, float]:
    return {t: pass_hat_k(len(v), sum(v), k) for t, v in tasks.items() if len(v) >= k}


def boot_ci(values: list[float], rng: random.Random) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    ms = sorted(mean(rng.choices(values, k=len(values))) for _ in range(BOOT))
    return (ms[int(0.025 * BOOT)], ms[int(0.975 * BOOT) - 1])


def summarize(name: str, sims: list[dict], max_k: int) -> dict:
    ok = [s for s in sims if not s["infra_error"]]
    tasks = by_task(sims)
    rng = random.Random(0)
    res = {
        "variant": name, "simulations": len(sims), "infra_errors": len(sims) - len(ok),
        "tasks": len(tasks), "trials_per_task": sorted({len(v) for v in tasks.values()}),
        "success_rate": mean(s["success"] for s in ok),
    }
    for k in range(1, max_k + 1):
        per = pass_k_per_task(tasks, k)
        if per:
            res[f"pass^{k}"] = mean(per.values())
            res[f"pass^{k}_ci95"] = boot_ci(list(per.values()), rng)
    for key in ("user_turns", "tool_calls", "agent_llm_calls", "blocks_guardrail", "blocks_loop",
                "blocks_budget", "blocks_invalid", "compressions", "api_retries", "forced_text",
                "agent_prompt_tokens", "agent_completion_tokens", "agent_cache_read", "agent_cache_write",
                "user_prompt_tokens", "user_completion_tokens", "agent_cost", "user_cost", "cost", "duration_s"):
        vals = [s[key] for s in ok if s.get(key) is not None]
        res[f"avg_{key}"] = mean(vals) if vals else None
        if key in ("cost", "agent_cost", "user_cost", "agent_prompt_tokens", "agent_completion_tokens",
                   "user_prompt_tokens", "user_completion_tokens", "agent_cache_read", "agent_cache_write",
                   "blocks_guardrail", "blocks_loop", "blocks_budget", "blocks_invalid", "compressions"):
            res[f"total_{key}"] = sum(vals)
    res["sims_with_guardrail_block"] = sum(1 for s in ok if s["blocks_guardrail"] > 0)
    res["sims_with_compression"] = sum(1 for s in ok if s["compressions"] > 0)
    term = defaultdict(int)
    for s in ok:
        term[s["termination"]] += 1
    res["terminations"] = dict(term)
    return res


def paired_diff(a: list[dict], b: list[dict], k: int) -> dict:
    """b 相对 a 的 pass^k 差值（按任务配对），给出 bootstrap 95% CI。"""
    pa, pb = pass_k_per_task(by_task(a), k), pass_k_per_task(by_task(b), k)
    common = sorted(set(pa) & set(pb), key=int)
    diffs = [pb[t] - pa[t] for t in common]
    lo, hi = boot_ci(diffs, random.Random(1))
    return {"k": k, "tasks": len(common), "diff": mean(diffs), "ci95": (lo, hi),
            "tasks_better": sum(d > 0 for d in diffs), "tasks_worse": sum(d < 0 for d in diffs)}


def fmt_ci(ci) -> str:
    return f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def main() -> None:
    argv = sys.argv[1:]
    out_name = "results"  # 默认写到 results/；跨模型等另一批运行用 --out results/<名字>，免得覆盖主报告
    if "--out" in argv:
        i = argv.index("--out")
        out_name = argv[i + 1]
        del argv[i : i + 2]
    runs = dict(arg.split("=", 1) for arg in argv)
    all_sims = {name: load_run(ROOT / path) for name, path in runs.items()}
    max_k = 4
    summaries = {}
    for name, sims in all_sims.items():
        n = min(len(v) for v in by_task(sims).values())
        summaries[name] = summarize(name, sims, min(max_k, n))
    diffs = {}
    if "baseline" in all_sims:
        for name in all_sims:
            if name != "baseline":
                n = min(min(len(v) for v in by_task(all_sims[name]).values()),
                        min(len(v) for v in by_task(all_sims["baseline"]).values()))
                diffs[name] = [paired_diff(all_sims["baseline"], all_sims[name], k) for k in (1, 2) if k <= n]

    out_dir = ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    per_task = {
        name: {t: v for t, v in sorted(by_task(sims).items(), key=lambda x: int(x[0]))}
        for name, sims in all_sims.items()
    }
    (out_dir / "summary.json").write_text(
        json.dumps({"runs": runs, "summaries": summaries, "paired_diffs_vs_baseline": diffs,
                    "per_task_success": per_task,
                    "per_simulation": {n: s for n, s in all_sims.items()}},
                   indent=1, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    lines = ["# 评测结果（自动生成：scripts/analyze.py）", ""]
    lines.append("| 变体 | 仿真数 | 任务×试验 | 成功率 | pass^1 [95% CI] | pass^2 [95% CI] | pass^4 | 平均用户轮数 | 平均工具调用 | 平均 agent LLM 调用 | 护栏拦截(总) | 压缩(总) | 平均成本/仿真 | 总成本 |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, s in summaries.items():
        p2 = f"{s['pass^2']:.3f} {fmt_ci(s['pass^2_ci95'])}" if "pass^2" in s else "-"
        p4 = f"{s['pass^4']:.3f}" if "pass^4" in s else "-"
        lines.append(
            f"| {name} | {s['simulations']} | {s['tasks']}×{s['trials_per_task']} | {s['success_rate']:.3f} | "
            f"{s['pass^1']:.3f} {fmt_ci(s['pass^1_ci95'])} | {p2} | {p4} | "
        )
        lines[-1] += (
            f"{s['avg_user_turns']:.1f} | {s['avg_tool_calls']:.1f} | {s['avg_agent_llm_calls']:.1f} | "
            f"{s['total_blocks_guardrail']} | {s['total_compressions']} | ${s['avg_cost']:.4f} | ${s['total_cost']:.3f} |"
        )
    lines += ["", "## 与 baseline 的配对差值（按任务配对，bootstrap 95% CI）", "",
              "| 变体 | k | 任务数 | pass^k 差值 | 95% CI | 变好任务数 | 变差任务数 |", "|---|---|---|---|---|---|---|"]
    for name, ds in diffs.items():
        for d in ds:
            lines.append(f"| {name} | {d['k']} | {d['tasks']} | {d['diff']:+.3f} | {fmt_ci(d['ci95'])} | {d['tasks_better']} | {d['tasks_worse']} |")
    lines += ["", "## token 与成本明细（每次仿真平均）", "",
              "| 变体 | agent 输入 token | 其中缓存读 | 其中缓存写 | agent 输出 token | 用户模拟器输入 | 用户模拟器输出 | agent 成本 | 用户模拟器成本 | 平均时长(s) | 终止原因 |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {s['avg_agent_prompt_tokens']:.0f} | {s['avg_agent_cache_read']:.0f} | {s['avg_agent_cache_write']:.0f} | "
            f"{s['avg_agent_completion_tokens']:.0f} | {s['avg_user_prompt_tokens']:.0f} | {s['avg_user_completion_tokens']:.0f} | "
            f"${s['avg_agent_cost']:.4f} | ${s['avg_user_cost']:.4f} | {s['avg_duration_s']:.0f} | {s['terminations']} |"
        )
    lines += ["", "## harness 机制触发情况", "",
              "| 变体 | 有护栏拦截的仿真 | 护栏拦截总数 | 死循环拦截 | 预算拦截 | 参数校验拦截 | 有压缩的仿真 | 压缩总次数 | API 重试 | 强制文字回复 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summaries.items():
        lines.append(
            f"| {name} | {s['sims_with_guardrail_block']} | {s['total_blocks_guardrail']} | {s['total_blocks_loop']} | "
            f"{s['total_blocks_budget']} | {s['total_blocks_invalid']} | {s['sims_with_compression']} | {s['total_compressions']} | "
            f"{s['avg_api_retries'] * (s['simulations'] - s['infra_errors']):.0f} | {s['avg_forced_text'] * (s['simulations'] - s['infra_errors']):.0f} |"
        )
    lines += ["", "## 逐任务成功次数（成功/试验）", "", "| 任务 | " + " | ".join(per_task) + " |",
              "|---|" + "---|" * len(per_task)]
    all_tasks = sorted({t for v in per_task.values() for t in v}, key=int)
    for t in all_tasks:
        lines.append(f"| {t} | " + " | ".join(
            f"{sum(per_task[n].get(t, []))}/{len(per_task[n].get(t, []))}" for n in per_task) + " |")
    total = sum(s["total_cost"] for s in summaries.values())
    lines += ["", f"所有运行合计估算成本：${total:.3f}（按 pricing.py 里各模型的公布价和 API 返回的 token 数估算，以账单为准）"]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
