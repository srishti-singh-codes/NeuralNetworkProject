"""File helpers. Stages talk to each other only through these files (CLAUDE.md rule 6)."""
from __future__ import annotations

import json
import os
import pickle
import shutil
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


class Partial:
    """Chunked checkpoint for one stage of one run, kept in <run_dir>/_partial/<stage>/.

    A stage splits its work into chunks with fixed keys (one batch, or a fixed block of prompts). Each finished
    chunk is written atomically, so a run that is paused, killed or crashes loses at most the chunk in flight.
    On restart the stage skips every chunk that exists. Because chunk boundaries are fixed, a resumed run uses
    exactly the batches an uninterrupted run would have used. When the stage completes, its final files are
    written and the chunks are deleted.
    """

    fail_after: int | None = None  # tests only: simulate an interruption after this many saved chunks

    def __init__(self, run_dir: Path, stage: str, prov: dict):
        self.dir = Path(run_dir) / "_partial" / stage
        self.dir.mkdir(parents=True, exist_ok=True)
        key = {k: prov[k] for k in ("config_hash", "host", "gpu")}
        meta = self.dir / "meta.json"
        if meta.exists():
            old = read_json(meta)
            if old != key:  # never mix hardware inside one run (brief, section 3)
                raise RuntimeError(f"{self.dir} was started on {old}; this machine is {key}. "
                                   "Finish it there, or rerun this stage with --force to start over here.")
        else:
            write_json(meta, key)
        self._saved = 0

    def _path(self, key: str) -> Path:
        return self.dir / f"{key}.pkl"

    def has(self, key: str) -> bool:
        return self._path(key).exists()

    def save(self, key: str, obj) -> None:
        tmp = self._path(key).with_suffix(".tmp")
        with open(tmp, "wb") as f:
            pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, self._path(key))
        self._saved += 1
        if Partial.fail_after is not None and self._saved >= Partial.fail_after:
            raise RuntimeError("simulated interruption")

    def load(self, key: str):
        with open(self._path(key), "rb") as f:
            return pickle.load(f)

    def count(self) -> int:
        return len(list(self.dir.glob("*.pkl")))

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)
        try:
            self.dir.parent.rmdir()
        except OSError:
            pass


def partial_count(run_dir: Path, stage: str) -> int:
    return len(list((Path(run_dir) / "_partial" / stage).glob("*.pkl")))
