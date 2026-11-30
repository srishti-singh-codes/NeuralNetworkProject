"""File helpers. Stages talk to each other only through these files (CLAUDE.md rule 6)."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd


def _atomic(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.with_name(path.name + ".tmp")


def stamp(rows: list[dict], prov: dict) -> list[dict]:
    return [{**r, **prov} for r in rows]


def write_jsonl(path: Path, rows: list[dict], prov: dict | None = None) -> None:
    tmp = _atomic(path)
    with open(tmp, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in (stamp(rows, prov) if prov else rows))
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_parquet(path: Path, rows: list[dict], prov: dict | None = None) -> None:
    tmp = _atomic(path)
    pd.DataFrame(stamp(rows, prov) if prov else rows).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_json(path: Path, obj: dict) -> None:
    tmp = _atomic(path)
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def is_done(path: Path, force: bool) -> bool:
    """Run directories are write-once: a finished file is skipped unless --force is given."""
    return path.exists() and not force


def preview(text: str, n: int = 80) -> str:
    """At most 80 characters of a model response may reach a log or the chat (CLAUDE.md rule 2)."""
    return text[:n].replace("\n", " ")
