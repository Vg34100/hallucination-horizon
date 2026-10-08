"""Append-only JSONL result storage with safe resume.

``generations.jsonl`` holds one record per generation attempt-group. A cell
``(state_id, serializer_id, model_id, sample_index)`` is *complete* once it
has a record with ``status == "ok"`` (the model returned output, whether or
not it parsed). Records with ``status == "error"`` (transport failure) are
kept as a log, and the cell is retried on resume.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Iterator

CellKey = tuple[str, str, str, int]


def cell_key(record: dict[str, Any]) -> CellKey:
    return (record["state_id"], record["serializer_id"], record["model_id"], int(record["sample_index"]))


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yields complete records. A final line without a trailing newline (a
    write interrupted mid-record) is skipped."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.endswith("\n"):
                break
            if line.strip():
                yield json.loads(line)


class GenerationLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.recovered_tail: str | None = None
        self._repair_tail()

    def _repair_tail(self) -> None:
        """Move an interrupted partial final line aside so appends stay valid."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        data = self.path.read_bytes()
        if data.endswith(b"\n"):
            return
        cut = data.rfind(b"\n") + 1
        self.recovered_tail = data[cut:].decode("utf-8", "replace")
        with self.path.with_name(self.path.name + ".partial_tail").open("a", encoding="utf-8") as f:
            f.write(self.recovered_tail + "\n")
        with self.path.open("r+b") as f:
            f.truncate(cut)

    def records(self) -> Iterator[dict[str, Any]]:
        return read_jsonl(self.path)

    def completed_keys(self) -> set[CellKey]:
        return {cell_key(r) for r in self.records() if r.get("status") == "ok"}

    def append(self, record: dict[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())


def dedupe_ok_records(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """First ``ok`` record per cell, plus the number of duplicates dropped."""
    seen: set[CellKey] = set()
    out: list[dict[str, Any]] = []
    dupes = 0
    for r in records:
        if r.get("status") != "ok":
            continue
        k = cell_key(r)
        if k in seen:
            dupes += 1
            continue
        seen.add(k)
        out.append(r)
    return out, dupes
