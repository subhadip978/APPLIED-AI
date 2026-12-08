"""Append-only JSONL run transcript (no database, no schema, no analysis)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


# [Observability] Appends every loop message, tool call, and event to runs/<task-id>.jsonl.
class Transcript:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._handle = path.open("a", encoding="utf-8", newline="\n")

    def _write(self, record: dict[str, Any]) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        self._handle.flush()

    def message(self, message: dict[str, Any]) -> None:
        self._write({"ts": time.time(), "kind": "message", "message": message})

    def tool(self, call: dict[str, Any], result: dict[str, Any]) -> None:
        self._write(
            {"ts": time.time(), "kind": "tool", "call": call, "result": result}
        )

    def event(self, name: str, **fields: Any) -> None:
        self._write({"ts": time.time(), "kind": "event", "event": name, **fields})

    def close(self) -> None:
        self._handle.close()

    def __enter__(self) -> "Transcript":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
