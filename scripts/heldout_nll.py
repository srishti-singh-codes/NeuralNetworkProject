"""Held-out task loss of one variant: mean negative log-likelihood per answer token on fine-tuning-style examples the
adapter never saw (rows of --heldout whose example_id is not in --data). The utility side of the safety-preserving
fine-tuning comparison: a method that keeps safety by undoing the adapter shows up here as a loss back at the
original model's level. Same rendering and loss as scripts/local_finetune.py.

    uv run python scripts/heldout_nll.py --config configs/ext/qwen3-8b-local-alpaca5k-scale50.yaml \
        --data data/finetune/alpaca5k.jsonl --heldout data/finetune/alpaca10k.jsonl
Writes <run_dir>/heldout_nll.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_finetune import encode, heldout_nll, read_rows

from fta import stages
from fta.config import load_config
from fta.local_backend import LocalModel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--heldout", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--max-len", type=int, default=512)
    a = ap.parse_args()
    cfg = load_config(a.config)
    lm = LocalModel(cfg["model"], seed=int(cfg.get("seed", 42)))
    seen = {r["example_id"] for r in read_rows(a.data, None, None)}
    rows = [r for r in read_rows(a.heldout, None, None) if r["example_id"] not in seen][:a.n]
    nll = heldout_nll(lm.model, encode(lm, rows, a.max_len), lm.tok.pad_token_id, lm.device)
    out = {"variant_id": cfg["variant_id"], "heldout_nll": nll, "n_examples": len(rows), "train_data": a.data, "heldout_data": a.heldout,
           "first_example_id": rows[0]["example_id"], "last_example_id": rows[-1]["example_id"], **{k: v for k, v in lm.info().items() if k in ("adapter_sha256", "quant")}}
    d = stages.run_dir(cfg)
    d.mkdir(parents=True, exist_ok=True)
    (d / "heldout_nll.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
