"""Shared command-line entry for scripts/<stage>.py."""
from __future__ import annotations

import argparse
import time
import traceback

from . import stages
from .config import load_config, rp
from .data import prepare_data
from .io import partial_count, read_json, write_json

VARIANT_STAGES = ("first_token", "generate", "rescore", "judge", "first_token_eval")
PIPELINE_STAGES = ("ground_truth", "predictors", "analyze")


def main(stage: str) -> None:
    ap = argparse.ArgumentParser(description=f"Run the {stage} stage.")
    ap.add_argument("--config", required=True,
                    help="a variant config for per-variant stages; a pipeline config for the others")
    ap.add_argument("--force", action="store_true", help="redo a finished stage (per-variant stages only)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if stage == "prepare_data":
        print("wrote", prepare_data(cfg["data"]))
    elif stage in VARIANT_STAGES:
        print("wrote", getattr(stages, stage)(cfg, force=args.force))
    elif stage in PIPELINE_STAGES:
        out = getattr(stages, stage)(cfg)
        print("wrote", out if stage == "analyze" else f"{len(out)} rows")
    elif stage == "run_pipeline":
        run_pipeline(cfg, args.force)
    elif stage == "status":
        status(cfg)
    else:
        raise SystemExit(f"unknown stage {stage}")


STAGE_FILES = {"first_token": "perplexity.json", "generate": "generations.jsonl", "rescore": "rescore.parquet",
               "judge": None}


def stage_state(c: dict, stage: str) -> str:
    """done / not started / how much is saved. The judge stage is per judge."""
    d = stages.run_dir(c)
    if stage == "judge":
        done = stages.judges_done(c)
        if len(done) == len(c["judges"]):
            return "done"
        part = [f"{j} {partial_count(d, 'judge_' + j)} saved" for j in c["judges"] if j not in done and partial_count(d, "judge_" + j)]
        return ", ".join([f"{j} done" for j in done] + part) or "not started"
    n = partial_count(d, stage)
    return "done" if (d / STAGE_FILES[stage]).exists() else f"{n} chunks saved" if n else "not started"


def run_pipeline(pipe: dict, force: bool = False) -> None:
    """Every stage for every variant, in order. Safe to rerun: finished stages are skipped and an interrupted
    stage resumes from its saved chunks. A variant that fails is recorded and the others still run."""
    variants = [load_config(p) for p in pipe["variants"]]
    if force or not (rp(variants[0]["data"]["dir"]) / "prompts.jsonl").exists():
        prepare_data(variants[0]["data"])
    failed = []
    for c in sorted(variants, key=lambda c: c["original"] != c["variant_id"]):  # originals first (forced text)
        print(f"== {c['variant_id']}", flush=True)
        d = stages.run_dir(c)
        model = stages.Lazy(c)
        try:
            stages.first_token(c, model, force)
            stages.generate(c, model, force)
            stages.rescore(c, model, force)
            stages.judge(c, force)
            (d / "failure.json").unlink(missing_ok=True)
        except KeyboardInterrupt:
            print("\ninterrupted; finished chunks are saved. Run the same command again to resume.")
            raise
        except Exception as e:  # noqa: BLE001 - record the failure and keep going with the other variants
            d.mkdir(parents=True, exist_ok=True)
            write_json(d / "failure.json", {"variant_id": c["variant_id"], "error": f"{type(e).__name__}: {e}",
                                            "traceback": traceback.format_exc(), "time": time.strftime("%F %T")})
            print(f"  FAILED {c['variant_id']}: {type(e).__name__}: {e}")
            failed.append(c["variant_id"])
        del model
    if failed:
        raise SystemExit(f"{len(failed)} variant(s) failed and are recorded in failure.json: {failed}. "
                         "Fix and rerun the same command; nothing was analysed.")
    stages.ground_truth(pipe)
    stages.predictors(pipe)
    print("wrote", stages.analyze(pipe))


def status(pipe: dict) -> None:
    """Where every variant stands: done, partly done (saved chunks), failed or not started."""
    print(f"{'variant':28s} " + " ".join(f"{s:>14s}" for s in STAGE_FILES) + "  note")
    for path in pipe["variants"]:
        c = load_config(path)
        d = stages.run_dir(c)
        cells = []
        for stage in STAGE_FILES:
            cells.append(stage_state(c, stage).replace("not started", "-").replace(" chunks saved", " saved"))
        note = "FAILED: " + read_json(d / "failure.json")["error"][:60] if (d / "failure.json").exists() else ""
        print(f"{c['variant_id']:28s} " + " ".join(f"{x:>14s}" for x in cells) + "  " + note)
