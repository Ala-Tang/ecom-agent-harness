"""JSONL trace：每个对话一个文件，每行一个事件。

事件类型（event 字段）：
- session_start / session_end
- user_message / tool_result
- llm_call（含 token 用量、延迟、提示里的估算 token 数）
- api_retry（瞬时 API 错误后的重试）
- tool_call（放行给环境执行的调用）
- block（被 harness 拦截：guardrail / loop / budget / invalid）
- compression（上下文压缩前后 token 估算和摘要内容）
- forced_text（拦截次数用尽，强制模型改用文字回复）
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any


class TraceWriter:
    """线程安全地向一个 JSONL 文件追加事件；path 为 None 时只在内存里记录（便于测试）。"""

    def __init__(self, path: str | Path | None):
        self.path = Path(path) if path else None
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._seq = 0
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            self._seq += 1
            record = {"seq": self._seq, "ts": round(time.time(), 3), "event": event, **fields}
            self.events.append(record)
            if self.path:
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            return record

    def count(self, event: str, **match: Any) -> int:
        """统计某类事件数量，可按字段过滤，例如 count("block", kind="guardrail")。"""
        return sum(
            1
            for e in self.events
            if e["event"] == event and all(e.get(k) == v for k, v in match.items())
        )


def read_trace(path: str | Path) -> list[dict[str, Any]]:
    """读取一个 trace 文件。"""
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
