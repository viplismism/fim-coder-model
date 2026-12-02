"""Read and write the shared per-file AST NDJSON format."""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path


def write_ndjson(records: Iterable[dict], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)


def load_ndjson(path: str | Path) -> list[dict]:
    with Path(path).open("r", encoding="utf-8", newline="") as fh:
        return [json.loads(line) for line in fh if line.strip()]
