"""评测用的固定任务子集。

选取规则（可复现）：
1. 取 τ²-bench retail 官方 test 划分（split_tasks.json 的 "test"，40 个任务）；
2. 只保留没有 nl_assertions 的任务（29 个）。这些任务的 reward 完全由数据库终态哈希决定，
   不需要 LLM 评委（τ²-bench 默认的 NL 断言评委是 OpenAI 模型，我们没有用）；
3. 因为实测单次仿真成本很低（见 results/），最终用了全部 29 个候选任务；
   sample_subset() 保留给需要更小子集时可复现地抽样。
"""

from __future__ import annotations

import random

CANDIDATES = [
    "5", "9", "12", "17", "18", "26", "27", "32", "33", "42", "49", "51", "53", "55", "56",
    "61", "64", "65", "71", "74", "77", "79", "86", "90", "94", "97", "100", "101", "102",
]
SEED = 2026
N_TASKS = len(CANDIDATES)


def sample_subset(n: int = N_TASKS, seed: int = SEED) -> list[str]:
    return sorted(random.Random(seed).sample(CANDIDATES, n), key=int)


TASK_SUBSET = sample_subset()
