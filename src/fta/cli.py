"""Shared command-line entry for scripts/<stage>.py."""
from __future__ import annotations

import argparse

from . import stages
from .config import load_config
from .data import prepare_data

VARIANT_STAGES = ("first_token", "generate", "rescore", "judge")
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
    else:
        raise SystemExit(f"unknown stage {stage}")


def run_pipeline(pipe: dict, force: bool = False) -> None:
    """Every stage for every variant in the pipeline config, in order. One model load per variant."""
    variants = [load_config(p) for p in pipe["variants"]]
    prepare_data(variants[0]["data"])
    for c in sorted(variants, key=lambda c: c["original"] != c["variant_id"]):  # originals first (forced text)
        print(f"== {c['variant_id']}")
        model = None
        if force or not (stages.run_dir(c) / "rescore.parquet").exists():
            model = stages.load_model(c)
        stages.first_token(c, model, force)
        stages.generate(c, model, force)
        stages.rescore(c, model, force)
        stages.judge(c, force)
        del model
    stages.ground_truth(pipe)
    stages.predictors(pipe)
    print("wrote", stages.analyze(pipe))
