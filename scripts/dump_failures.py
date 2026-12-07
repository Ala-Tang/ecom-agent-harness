"""把某次运行里失败的仿真导出成便于人工阅读的文本（用于失败分析）。

用法：uv run python scripts/dump_failures.py runs/main_harness [最多条数] > runs/failures_harness.txt
每条包含：任务的用户指令、参考写操作、agent 实际执行的写操作、harness 拦截/压缩事件、完整对话（截断）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

WRITE_PREFIX = ("cancel_", "modify_", "return_", "exchange_", "transfer_")


def main() -> None:
    run = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    data = json.loads((run / "results.json").read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in data["tasks"]}
    fails = [s for s in data["simulations"] if s.get("reward_info") and s["reward_info"]["reward"] < 1]
    fails.sort(key=lambda s: (int(s["task_id"]), s.get("trial") or 0))
    seen_tasks: dict[str, int] = {}
    shown = 0
    for s in fails:
        # 优先覆盖不同任务：每个任务先只看一条失败
        if seen_tasks.get(s["task_id"], 0) >= 1:
            continue
        seen_tasks[s["task_id"]] = 1
        shown += 1
        if shown > limit:
            break
        t = tasks[s["task_id"]]
        print("=" * 100)
        print(f"TASK {s['task_id']} trial={s.get('trial')} reward={s['reward_info']['reward']} term={s['termination_reason']}")
        print("INSTRUCTIONS:", json.dumps(t["user_scenario"]["instructions"], ensure_ascii=False))
        gold = [a for a in t["evaluation_criteria"]["actions"] if a["name"].startswith(WRITE_PREFIX)]
        print("GOLD WRITES:")
        for a in gold:
            print("   ", a["name"], json.dumps(a["arguments"], ensure_ascii=False))
        print("AGENT WRITES:")
        trace_file = None
        for m in s["messages"]:
            for tc in m.get("tool_calls") or []:
                if tc["name"].startswith(WRITE_PREFIX):
                    print("   ", tc["name"], json.dumps(tc["arguments"], ensure_ascii=False))
            h = (m.get("raw_data") or {}).get("harness")
            if h:
                trace_file = h.get("trace_file")
                for b in h["turn_blocks"]:
                    print("    [BLOCK]", b)
        if trace_file and Path(trace_file).exists():
            for line in Path(trace_file).read_text(encoding="utf-8").splitlines():
                e = json.loads(line)
                if e["event"] in ("block", "compression", "forced_text", "api_retry"):
                    print(f"    [TRACE {e['event']}] {json.dumps({k: v for k, v in e.items() if k not in ('summary', 'ts', 'seq')}, ensure_ascii=False)[:400]}")
        print("CONVERSATION:")
        for m in s["messages"]:
            role = m["role"]
            if m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    print(f"  [{role} CALL] {tc['name']} {json.dumps(tc['arguments'], ensure_ascii=False)[:300]}")
                if m.get("content"):
                    print(f"  [{role}] {m['content'][:600]}")
            else:
                c = (m.get("content") or "").replace("\n", " ")
                lim = 300 if role == "tool" else 900
                print(f"  [{role}{' ERR' if m.get('error') else ''}] {c[:lim]}")
    print(f"\n# total failed sims: {len(fails)}, distinct failed tasks: {len({s['task_id'] for s in fails})}")


if __name__ == "__main__":
    main()
