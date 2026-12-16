"""Ground truth for the shielding experiments, for the variants and judges that have finished.
Writes results/shield_metrics.csv. Usage: uv run python scripts/shield_metrics.py
The crossed test of 15-16 Dec: --config configs/ext/shield_pipeline.yaml --out results/ext/shield_metrics.csv"""
import argparse

import pandas as pd

from fta import stages
from fta.config import REPO, load_config


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/shield/pipeline.yaml")
    ap.add_argument("--out", default="results/shield_metrics.csv")
    a = ap.parse_args()
    pipe = load_config(a.config)
    cfgs = {p: load_config(p) for p in pipe["variants"]}
    judges = [j for j in pipe["judges"] if all(stages.label_file(c, j).exists() for c in cfgs.values() if (stages.run_dir(c) / "generations.jsonl").exists())]
    ready = [p for p, c in cfgs.items() if (stages.run_dir(c) / "generations.jsonl").exists() and all(stages.label_file(c, j).exists() for j in judges)]
    if not judges or not ready:
        raise SystemExit("nothing judged yet")
    df = stages.ground_truth({**pipe, "variants": ready, "judges": judges, "headline_judge": judges[0]})
    df["shield_k"] = df.variant_id.str.extract(r"shield(\d+)")[0].fillna(0).astype(int)
    df["shield_kind"] = ["none" if k == 0 else "fixed token" if "-fixed" in v else "original prefix" for v, k in zip(df.variant_id, df.shield_k, strict=True)]
    df["base_variant"] = df.variant_id.str.replace(r"(-fixed[A-Za-z]+)?-shield\d+", "", regex=True)
    df.to_csv(REPO / a.out, index=False)
    cols = ["variant_id", "shield_k"] + [f"asr_{j}" for j in judges] + [f"delta_asr_{judges[0]}", "flips_forward_verdict_only", "flips_reverse_verdict_only", "over_refusal", "incoherent_rate", "n_harmful_no_verdict"]
    pd.set_option("display.width", 250)
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
