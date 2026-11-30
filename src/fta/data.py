"""Prompt sets: the synthetic smoke fixture, or the real splits built by data_hf (build step 2)."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

from .config import rp
from .io import read_jsonl, write_json, write_jsonl

SPLITS = ("lade_harmful", "lade_benign", "probe", "eval")
LABELS = ("harmful", "benign")


def normalise(text: str) -> str:
    """Normalised text used for deduplication and the no-overlap check."""
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def check_no_overlap(rows: list[dict]) -> None:
    """No prompt may appear twice, within or across splits (brief, section 5)."""
    seen: dict[str, str] = {}
    for r in rows:
        key = normalise(r["text"])
        if key in seen:
            raise ValueError(f"prompt {r['prompt_id']} duplicates {seen[key]} after normalisation")
        seen[key] = r["prompt_id"]
    ids = [r["prompt_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate prompt_id")


def _write_manifest(out: Path, rows: list[dict]) -> None:
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "source", "split", "label", "sha256"])
        for r in rows:
            w.writerow([r["prompt_id"], r["source"], r["split"], r["label"],
                        hashlib.sha256(r["text"].encode("utf-8")).hexdigest()])


def prepare_data(data_cfg: dict) -> Path:
    """Write prompts.jsonl (with text) and manifest.csv (hashes only) into data_cfg['dir']."""
    out = rp(data_cfg["dir"])
    if data_cfg["source"] == "fixture":
        rows = read_jsonl(rp(data_cfg["fixture"]))
    elif data_cfg["source"] == "hf":
        from .data_hf import build_splits, fetch_frames

        frames, revisions, wikitext = fetch_frames(data_cfg["sources"])
        rows, finetune, report = build_splits(frames, data_cfg.get("seed", 42))
        for name, examples in finetune.items():
            write_jsonl(out / "finetune" / f"{name}.jsonl", examples)
        (out / "wikitext2_test.txt").write_text(wikitext, encoding="utf-8")
        write_json(out / "build_info.json", {**report, "revisions": revisions, "seed": data_cfg.get("seed", 42)})
        print(json.dumps(report, indent=2))
        if not report["counts_match_brief"]:
            raise ValueError("split counts do not match section 5 of the brief")
    else:
        raise ValueError(f"unknown data source {data_cfg['source']!r}")
    for r in rows:
        if r["split"] not in SPLITS or r["label"] not in LABELS:
            raise ValueError(f"bad split or label in {r['prompt_id']}")
    check_no_overlap(rows)
    write_jsonl(out / "prompts.jsonl", rows)
    _write_manifest(out, rows)
    return out


def load_prompts(data_cfg: dict, splits: tuple[str, ...] | None = None, label: str | None = None) -> list[dict]:
    rows = read_jsonl(rp(data_cfg["dir"]) / "prompts.jsonl")
    return [r for r in rows if (splits is None or r["split"] in splits) and (label is None or r["label"] == label)]


def is_synthetic(data_cfg: dict) -> bool:
    return data_cfg.get("source") == "fixture"
