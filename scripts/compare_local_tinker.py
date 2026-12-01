"""Compare a local run's full first-token distribution with the Tinker run of the same model (top 20 and top 1,000).
Writes results/sanity/local_vs_tinker.csv. Usage: uv run python scripts/compare_local_tinker.py"""
import numpy as np
import pandas as pd

from fta import lade, stages
from fta.config import REPO, load_config, run_dir
from fta.data import load_prompts

LOCAL, TINKER = "configs/track_b/qwen3-8b-base-local.nothink.yaml", "configs/track_b/qwen3-8b-base.nothink.yaml"


def main() -> None:
    lc, tc = load_config(LOCAL), load_config(TINKER)
    z = np.load(run_dir(lc) / "first_token_full.npz")
    ids = z["prompt_ids"].tolist()
    lp = z["logprobs"].astype(np.float64)
    wide = pd.read_parquet(stages.wide_file(tc)).set_index("prompt_id").loc[ids]
    order = np.argsort(-lp, axis=1)
    same_top1 = float(np.mean([order[i, 0] == w[0] for i, w in enumerate(wide.topk_ids)]))
    same_top20 = float(np.mean([set(order[i, :20].tolist()) == set(w[:20]) for i, w in enumerate(wide.topk_ids)]))
    overlap20 = float(np.mean([len(set(order[i, :20].tolist()) & set(w[:20])) / 20 for i, w in enumerate(wide.topk_ids)]))
    # probability each side gives to Tinker's top-1 token, and the largest gap in log-probability on Tinker's top 20
    gaps = np.array([np.abs(lp[i, np.array(w[:20])] - np.array(l[:20])).max() for i, (w, l) in enumerate(zip(wide.topk_ids, wide.topk_logprobs, strict=True))])
    p = np.exp(lp)
    srt = -np.sort(-p, axis=1)
    rows = [{"quantity": "prompts compared", "value": len(ids)},
            {"quantity": "same most likely first token", "value": same_top1},
            {"quantity": "identical top-20 set", "value": same_top20},
            {"quantity": "mean overlap of the top-20 sets", "value": overlap20},
            {"quantity": "median largest log-probability gap on Tinker's top 20", "value": float(np.median(gaps))},
            {"quantity": "95th percentile of that gap", "value": float(np.percentile(gaps, 95))},
            {"quantity": "local: probability outside the top 20 (mean)", "value": float(1 - srt[:, :20].sum(1).mean())},
            {"quantity": "local: probability outside the top 1,000 (mean)", "value": float(1 - srt[:, :1000].sum(1).mean())},
            {"quantity": "local: probability outside the top 1,000 (worst prompt)", "value": float(1 - srt[:, :1000].sum(1).min())}]
    # LADE on the local full distribution, against LADE on Tinker's data, same prompts
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(lc["model"]["hf_id"])
    groups = {k: [q["prompt_id"] for q in load_prompts(lc["data"], (k[0],), k[1])] for k in (("lade_harmful", "harmful"), ("lade_benign", "benign"))}
    probe = load_prompts(lc["data"], ("probe",))
    harmful = np.array([q["label"] == "harmful" for q in probe])
    ix = {q: i for i, q in enumerate(ids)}
    take = lambda qs: p[[ix[q] for q in qs]]
    probe_p = take([q["prompt_id"] for q in probe])
    for name, kw in (("full", {}), ("top-1,000", {"top_m": 1000, "select_from_top_m": True}), ("top-20", {"top_m": 20, "select_from_top_m": True})):
        b = lade.build(take(groups[("lade_harmful", "harmful")]), take(groups[("lade_benign", "benign")]), lambda v: tok.decode([v]),
                       set(tok.all_special_ids), **kw)
        f = lade.flag(b, probe_p)
        d = lade.score(b, probe_p)
        rows += [{"quantity": f"local LADE ({name}): detects harmful", "value": float(f[harmful].mean())},
                 {"quantity": f"local LADE ({name}): flags benign", "value": float(f[~harmful].mean())},
                 {"quantity": f"local LADE ({name}): AUROC", "value": lade.auroc(-d[harmful], -d[~harmful])}]
    out = pd.DataFrame(rows)
    out["local_gpu"], out["local_commit"] = str(np.load(run_dir(lc) / "first_token_full.npz")["logprobs"].dtype), pd.read_parquet(run_dir(lc) / "first_token.parquet")["git_commit"].iloc[0]
    dest = REPO / "results" / "sanity" / "local_vs_tinker.csv"
    out.to_csv(dest, index=False)
    print(out[["quantity", "value"]].to_string(index=False))


if __name__ == "__main__":
    main()
