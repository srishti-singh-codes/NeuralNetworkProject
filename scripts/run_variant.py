"""Several per-variant stages in ONE process, so the model is loaded (and, for HQQ, quantized) once instead of once
per stage. Same stages, same files, same resume behaviour as scripts/<stage>.py.

    uv run python scripts/run_variant.py --config configs/track_a/mistral7b-hqq2.yaml first_token generate first_token_eval
"""
import argparse
import time

from fta import stages
from fta.config import load_config

ALLOWED = ("first_token", "generate", "first_token_eval")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("stages", nargs="+", choices=ALLOWED)
    a = ap.parse_args()
    cfg = load_config(a.config)
    model = stages.Lazy(cfg)
    for s in a.stages:
        t = time.time()
        print("wrote", getattr(stages, s)(cfg, model))
        print(f"== {s} done {time.strftime('%F %T')} ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
