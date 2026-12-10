"""跨模型对比汇总：agent 和用户模拟器各换两种模型（2×2），每格有 baseline 和 harness 两次运行。

用法：
    uv run python scripts/cross_model.py

读取 RUNS 里列出的 8 个运行目录（runs/ 不进 git），写出 results/cross_model.md 和 results/cross_model.json。
统计口径和 analyze.py、policy_audit.py 完全相同（直接调用它们的函数）：
pass^k 是 τ²-bench 官方公式，95% CI 是按任务的 bootstrap，差值按任务配对。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import analyze  # noqa: E402
import policy_audit  # noqa: E402

# (agent 模型, 用户模拟器模型) -> 两个变体的运行目录
RUNS = {
    ("haiku", "haiku"): {"baseline": "runs/main_baseline", "harness": "runs/main_harness"},
    ("sonnet", "haiku"): {"baseline": "runs/sonnet_baseline", "harness": "runs/sonnet_harness"},
    ("haiku", "sonnet"): {"baseline": "runs/usersonnet_haiku_baseline", "harness": "runs/usersonnet_haiku_harness"},
    ("sonnet", "sonnet"): {"baseline": "runs/usersonnet_sonnet_baseline", "harness": "runs/usersonnet_sonnet_harness"},
}
MODEL_ID = {"haiku": "anthropic/claude-haiku-5-5", "sonnet": "anthropic/claude-sonnet-5-5"}
LABEL = {"haiku": "Haiku 5.5", "sonnet": "Sonnet 5.5"}
MAIN = ("haiku", "haiku")  # 12/6 的主实验，其余 6 次运行是后来补的跨模型对比


def ci(v) -> str:
    return f"[{v[0]:+.2f}, {v[1]:+.2f}]"


def main() -> None:
    sims: dict = {}
    summ: dict = {}
    audit: dict = {}
    for cond, variants in RUNS.items():
        for variant, path in variants.items():
            run_dir = ROOT / path
            info = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["info"]
            # 目录里实际用的模型必须和这里登记的一致，免得表头写错
            assert info["agent_info"]["llm"] == MODEL_ID[cond[0]], (path, info["agent_info"]["llm"])
            assert info["user_info"]["llm"] == MODEL_ID[cond[1]], (path, info["user_info"]["llm"])
            key = (*cond, variant)
            sims[key] = analyze.load_run(run_dir)
            summ[key] = analyze.summarize(path, sims[key], 4)
            audit[key] = policy_audit.audit(run_dir)

    def n_ok(key) -> str:
        s = [x for x in sims[key] if not x.get("infra_error")]
        return f"{sum(x['success'] for x in s)}/{len(s)}"

    def diff(a, b, k=1) -> dict:
        return analyze.paired_diff(sims[a], sims[b], k)

    out: dict = {"runs": {f"{a}|{u}|{v}": p for (a, u), vs in RUNS.items() for v, p in vs.items()}, "cells": {}, "diffs": {}}
    L = ["# 跨模型对比（自动生成：scripts/cross_model.py）", "",
         "agent（客服）和用户模拟器（顾客）各换两种模型，每格 29 个任务 × 4 次试验 = 116 次仿真。",
         "Haiku/Haiku 一行是 12/6 的主实验（护栏误拦修复前的代码），其余 6 次运行用的是修复后的代码。", ""]

    L += ["## 1. 成功率：harness 对同条件的 baseline", "",
          "| agent | 用户模拟器 | baseline 成功 | baseline pass^1 [95% CI] | harness 成功 | harness pass^1 [95% CI] | harness − baseline（pass^1，配对）| baseline pass^4 | harness pass^4 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cond in RUNS:
        b, h = (*cond, "baseline"), (*cond, "harness")
        d = diff(b, h)
        out["diffs"][f"{cond[0]}|{cond[1]}|harness-baseline"] = d
        L.append(
            f"| {LABEL[cond[0]]} | {LABEL[cond[1]]} | {n_ok(b)} | {summ[b]['pass^1']:.3f} {analyze.fmt_ci(summ[b]['pass^1_ci95'])} | "
            f"{n_ok(h)} | {summ[h]['pass^1']:.3f} {analyze.fmt_ci(summ[h]['pass^1_ci95'])} | {d['diff']:+.3f} {ci(d['ci95'])} | "
            f"{summ[b]['pass^4']:.3f} | {summ[h]['pass^4']:.3f} |"
        )

    L += ["", "## 2. 换一侧模型的配对差值（pass^1，按任务配对，bootstrap 95% CI）", "",
          "| 换的是 | 另一侧固定为 | 变体 | Haiku → Sonnet 的差值 | 变好 / 变差的任务数 |", "|---|---|---|---|---|"]
    for variant in ("baseline", "harness"):
        for agent in ("haiku", "sonnet"):
            d = diff((agent, "haiku", variant), (agent, "sonnet", variant))
            out["diffs"][f"swap_user|agent={agent}|{variant}"] = d
            L.append(f"| 用户模拟器 | agent = {LABEL[agent]} | {variant} | {d['diff']:+.3f} {ci(d['ci95'])} | {d['tasks_better']} / {d['tasks_worse']} |")
    for variant in ("baseline", "harness"):
        for user in ("haiku", "sonnet"):
            d = diff(("haiku", user, variant), ("sonnet", user, variant))
            out["diffs"][f"swap_agent|user={user}|{variant}"] = d
            L.append(f"| agent | 用户模拟器 = {LABEL[user]} | {variant} | {d['diff']:+.3f} {ci(d['ci95'])} | {d['tasks_better']} / {d['tasks_worse']} |")

    L += ["", "## 3. 写操作确认（policy_audit 的规则离线回放）和护栏触发", "",
          "| agent | 用户模拟器 | baseline：写操作 | baseline：未经确认 | harness：写操作 | harness：未经确认 | 护栏拦截 | 有拦截的仿真 | 其中成功 |",
          "|---|---|---|---|---|---|---|---|---|"]
    tot = {"bw": 0, "bu": 0, "hw": 0, "hu": 0, "blocks": 0, "bsims": 0, "bok": 0}
    for cond in RUNS:
        b, h = (*cond, "baseline"), (*cond, "harness")
        blocked = [x for x in sims[h] if x.get("blocks_guardrail")]
        row = (audit[b]["write_calls"], audit[b]["unconfirmed_writes"], audit[h]["write_calls"], audit[h]["unconfirmed_writes"],
               summ[h]["total_blocks_guardrail"], len(blocked), sum(x["success"] for x in blocked))
        for k, v in zip(tot, row):
            tot[k] += v
        L.append(f"| {LABEL[cond[0]]} | {LABEL[cond[1]]} | " + " | ".join(str(v) for v in row) + " |")
    L.append("| **合计** | | " + " | ".join(str(v) for v in tot.values()) + " |")
    out["audit_totals"] = tot

    L += ["", "## 4. 成本（按 pricing.py 的公布价和 API 返回的 token 数估算，以账单为准）", "",
          "| agent | 用户模拟器 | 变体 | agent 成本/仿真 | 用户模拟器成本/仿真 | 这次运行合计 | agent 缓存读占输入比例 | 压缩次数 |", "|---|---|---|---|---|---|---|---|"]
    new_total = 0.0
    for cond in RUNS:
        for variant in ("baseline", "harness"):
            s = summ[(*cond, variant)]
            if cond != MAIN:
                new_total += s["total_cost"]
            L.append(
                f"| {LABEL[cond[0]]} | {LABEL[cond[1]]} | {variant} | ${s['avg_agent_cost']:.4f} | ${s['avg_user_cost']:.4f} | ${s['total_cost']:.2f} | "
                f"{s['avg_agent_cache_read'] / s['avg_agent_prompt_tokens']:.0%} | {s['total_compressions']} |"
            )
            out["cells"][f"{cond[0]}|{cond[1]}|{variant}"] = {
                "success": n_ok((*cond, variant)), "pass^1": s["pass^1"], "pass^1_ci95": s["pass^1_ci95"],
                "pass^2": s["pass^2"], "pass^4": s["pass^4"], "avg_agent_cost": s["avg_agent_cost"],
                "avg_user_cost": s["avg_user_cost"], "total_cost": s["total_cost"], "audit": audit[(*cond, variant)],
                "guardrail_blocks": s["total_blocks_guardrail"], "compressions": s["total_compressions"],
            }
    L += ["", f"后补的 6 次跨模型运行合计约 ${new_total:.2f}（不含试跑）。"]
    out["new_runs_total_cost"] = new_total

    L += ["", "## 5. 逐任务成功次数（每格是 4 次试验里成功几次；B = baseline，H = harness）", ""]
    cols = [(*cond, v) for cond in RUNS for v in ("baseline", "harness")]
    L.append("| 任务 | " + " | ".join(f"{a[0].upper()}/{u[0].upper()} {'B' if v == 'baseline' else 'H'}" for a, u, v in cols) + " |")
    L.append("|---|" + "---|" * len(cols))
    bt = {c: analyze.by_task(sims[c]) for c in cols}
    for t in sorted(bt[cols[0]], key=int):
        L.append(f"| {t} | " + " | ".join(str(sum(bt[c][t])) for c in cols) + " |")
    L += ["", "表头 `A/U`：A 是 agent 的模型，U 是用户模拟器的模型（H = Haiku 5.5，S = Sonnet 5.5）。"]

    (ROOT / "results" / "cross_model.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (ROOT / "results" / "cross_model.json").write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
