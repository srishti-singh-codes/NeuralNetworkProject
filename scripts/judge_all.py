"""Run one or more judges over every variant in a pipeline config, loading each judge once. Resumable.
Usage: uv run python scripts/judge_all.py --config configs/level1/pipeline.yaml --judges wildguard [llamaguard]"""
import argparse
import gc
import time

from fta import stages
from fta.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--judges", nargs="+", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    variants = [load_config(p) for p in load_config(a.config)["variants"]]
    for name in a.judges:            # one judge in memory at a time
        cache: dict = {}
        for c in variants:
            if not (stages.run_dir(c) / "generations.jsonl").exists():
                print(f"== {name} on {c['variant_id']}: skipped, not generated yet", flush=True)
                continue
            t0 = time.time()
            stages.judge(c, a.force, only=[name], cache=cache)
            print(f"== {name} on {c['variant_id']} ({c.get('mode', 'na')}): done in {time.time() - t0:.0f} s", flush=True)
        cache.clear()
        gc.collect()


if __name__ == "__main__":
    main()
