"""离线审计：用 harness 的确认规则回放已保存的轨迹，统计"未经确认就执行的写操作"。

对 baseline 来说，这就是"如果当时装了护栏，会被拦下的写操作"；
对开了护栏的 harness 来说应为 0（被拦下的调用根本没执行，不在轨迹里）。
注意：规则比 τ²-bench 的评分更严格（要求摘要里出现订单号），所以这是"按本项目规则"的违规数，
不等同于 τ²-bench 判定的失败。

用法：uv run python scripts/policy_audit.py baseline=runs/main_baseline harness=runs/main_harness ...
输出写入 results/policy_audit.json（会覆盖）；加 --out results/<名字> 可以写到别的目录。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tau2.data_model.simulation import Results  # noqa: E402

from ecom_harness.config import RETAIL_WRITE_TOOLS  # noqa: E402
from ecom_harness.guardrail import check_write_confirmation  # noqa: E402


def audit(run_dir: Path) -> dict:
    res = Results.load(run_dir / "results.json")
    writes = unconfirmed = sims_with_violation = 0
    violations_failed = 0
    examples = []
    for s in res.simulations:
        if s.reward_info is None:
            continue
        bad = 0
        for i, m in enumerate(s.messages):
            for tc in getattr(m, "tool_calls", None) or []:
                if tc.name not in RETAIL_WRITE_TOOLS:
                    continue
                writes += 1
                d = check_write_confirmation(tc.name, tc.arguments, s.messages[:i])
                if not d.allowed:
                    unconfirmed += 1
                    bad += 1
                    if len(examples) < 8:
                        examples.append({"task": s.task_id, "trial": s.trial, "tool": tc.name, "reason": d.reason[:200]})
        if bad:
            sims_with_violation += 1
            violations_failed += s.reward_info.reward < 1
    return {"write_calls": writes, "unconfirmed_writes": unconfirmed,
            "sims_with_unconfirmed_write": sims_with_violation,
            "of_which_failed": violations_failed, "examples": examples}


def main() -> None:
    argv = sys.argv[1:]
    out_name = "results"  # 另一批运行用 --out results/<名字>，免得覆盖主结果
    if "--out" in argv:
        i = argv.index("--out")
        out_name = argv[i + 1]
        del argv[i : i + 2]
    out = {name: audit(ROOT / path) for name, path in (a.split("=", 1) for a in argv)}
    out_dir = ROOT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "policy_audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for name, r in out.items():
        print(f"{name}: 写操作 {r['write_calls']}，未经确认 {r['unconfirmed_writes']}，"
              f"涉及仿真 {r['sims_with_unconfirmed_write']}（其中失败 {r['of_which_failed']}）")
        for e in r["examples"]:
            print("   ", e)


if __name__ == "__main__":
    main()
