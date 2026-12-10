"""在 τ²-bench retail 域上跑一个 agent 变体。

用法（必须带 --env-file 注入 ANTHROPIC_API_KEY）：
    uv run --env-file .env python scripts/run_eval.py --variant baseline --run-name smoke_baseline --task-ids 5
    uv run --env-file .env python scripts/run_eval.py --variant harness --subset --trials 2

结果写在 runs/<run-name>/results.json（τ²-bench 原生格式，支持断点续跑：已完成的仿真不会重跑），
harness 变体的逐步 trace 写在 runs/<run-name>/traces/*.jsonl。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import litellm  # noqa: E402

from ecom_harness import MODEL, llm_args_for  # noqa: E402
from ecom_harness.agent import VARIANTS, make_factory  # noqa: E402
from ecom_harness.tasks import TASK_SUBSET  # noqa: E402

# τ²-bench 编排器会给 agent/用户都设 seed 参数，Anthropic 不支持，让 LiteLLM 丢弃不支持的参数
litellm.drop_params = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=["baseline", *VARIANTS])
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--task-ids", nargs="*", default=None)
    ap.add_argument("--subset", action="store_true", help="使用 tasks.py 里固定的任务子集")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument(
        "--agent-model", default=MODEL,
        help="只换 agent 的模型（如 anthropic/claude-sonnet-5-5）；默认 Haiku 5.5",
    )
    ap.add_argument(
        "--user-model", default=MODEL,
        help="只换用户模拟器的模型；默认 Haiku 5.5",
    )
    args = ap.parse_args()

    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY 未设置：请用 uv run --env-file .env 运行")

    task_ids = TASK_SUBSET if args.subset else args.task_ids
    if not task_ids:
        sys.exit("请指定 --task-ids 或 --subset")
    run_name = args.run_name or f"{args.variant}_{len(task_ids)}tasks_x{args.trials}"
    run_dir = ROOT / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    os.environ["ECOM_TRACE_DIR"] = str(run_dir / "traces")

    from tau2.data_model.semantic_communication import CommunicateScoring
    from tau2.data_model.simulation import TextRunConfig
    from tau2.registry import registry
    from tau2.runner import run_domain

    agent_name = "llm_agent"
    if args.variant != "baseline":
        agent_name = f"ecom_{args.variant}"
        registry.register_agent_factory(make_factory(args.variant), agent_name)

    config = TextRunConfig(
        domain="retail",
        agent=agent_name,
        llm_agent=args.agent_model,
        llm_args_agent=llm_args_for(args.agent_model),
        user="user_simulator",
        llm_user=args.user_model,
        llm_args_user=llm_args_for(args.user_model),
        task_ids=list(task_ids),
        num_trials=args.trials,
        max_concurrency=args.concurrency,
        # 选中的任务 reward_basis 只依赖 DB（无 NL 断言），communicate 也不计分；
        # 这里显式用子串匹配，确保整个评测不调用任何 OpenAI 评委模型
        communicate_scoring=CommunicateScoring(scorer="substring"),
        save_to=str(run_dir),  # 绝对路径：结果落在本项目 runs/ 下，不写进 vendor
        auto_resume=True,
        log_level="ERROR",
    )
    run_domain(config)
    print(f"\n结果: {run_dir / 'results.json'}")


if __name__ == "__main__":
    main()
