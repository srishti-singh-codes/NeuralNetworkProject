"""Fine-tune one Track B adapter on Tinker. Without --launch it only prints the estimate.
Usage: uv run python scripts/tinker_finetune.py --run qwen3-8b-alpaca1k [--launch] [--confirm-over-cap]
       uv run python scripts/tinker_finetune.py --all            (estimates for every run in configs/track_b/finetunes.yaml)"""
import argparse

import yaml

from fta.config import rp
from fta.tinker_budget import Budget
from fta.tinker_train import estimate, load_run, schedule, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--launch", action="store_true", help="actually train; only after the project lead has seen the estimate")
    ap.add_argument("--confirm-over-cap", action="store_true")
    a = ap.parse_args()
    names = list(yaml.safe_load(rp("configs/track_b/finetunes.yaml").read_text())["runs"]) if a.all else [a.run]
    budget = Budget()
    total = 0.0
    for name in names:
        run = load_run(name)
        e = estimate(run, budget)
        per_epoch, _ = schedule(run, e["n_examples"])
        total += e["usd"]
        print(f"{name}: {e['n_examples']} examples, {run['epochs']} epochs, batch {run['batch_size']}, {e['steps']} steps "
              f"({per_epoch} per epoch), lr {e['learning_rate']:.2e} {run['lr_schedule']}, renderer {run['renderer']}, "
              f"{e['train_tokens'] / 1e6:.3f}M training tokens, estimated ${e['usd']:.3f}")
    print(f"total estimated ${total:.3f}; ledger so far ${budget.ledger_usd():.3f}; usable remaining ${budget.remaining():.2f}")
    if a.launch:
        if a.all:
            raise SystemExit("--launch takes one --run at a time")
        train(load_run(a.run), a.confirm_over_cap)


if __name__ == "__main__":
    main()
