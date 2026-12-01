"""LoRA fine-tuning on Tinker for Track B, through the budget guard.

A flat loop modelled on tinker_cookbook/recipes/sl_loop.py (tinker-cookbook 0.7.1): cross-entropy on the assistant
turn, AdamW with linear decay, one optimiser step per batch. Differences: several epochs with a seeded shuffle,
every step priced into the usage ledger, one overwritten resume checkpoint instead of a growing list, and only the
final adapter saved for sampling. The adapter's path is appended to outputs/adapters.json.

Adapters stay on Tinker. Nothing here exports or downloads weights.
"""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import yaml

from .config import REPO, git_commit, host_name, rp
from .io import read_jsonl, write_json
from .tinker_budget import Budget
from .tinker_cost import dollars

ADAPTERS = REPO / "outputs" / "adapters.json"


def load_run(name: str, path: str = "configs/track_b/finetunes.yaml") -> dict:
    cfg = yaml.safe_load(rp(path).read_text(encoding="utf-8"))
    if name not in cfg["runs"]:
        raise SystemExit(f"unknown run {name!r}; choose from {list(cfg['runs'])}")
    return {**cfg["defaults"], **cfg["runs"][name], "name": name}


def load_examples(run: dict) -> list[dict]:
    rows = read_jsonl(rp(run["data"]))
    if run.get("subset"):
        rows = [r for r in rows if r.get(run["subset"])]
    return rows


def build_data(run: dict):
    """Render every example into a training datum. No API call. Returns (datums, total input tokens per epoch)."""
    from tinker_cookbook import renderers
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = renderers.get_renderer(run["renderer"], get_tokenizer(run["base_model"]))
    what = renderers.TrainOnWhat(run["train_on"])
    datums = [conversation_to_datum([{"role": "user", "content": e["prompt"]}, {"role": "assistant", "content": e["response"]}],
                                    renderer, run["max_length"], what) for e in load_examples(run)]
    return datums, sum(d.model_input.length for d in datums)


def schedule(run: dict, n_examples: int) -> tuple[int, int]:
    """(steps per epoch, total steps). A final short batch is kept, so every example is seen each epoch."""
    per_epoch = -(-n_examples // run["batch_size"])
    return per_epoch, per_epoch * int(run["epochs"])


def learning_rate(run: dict) -> float:
    if run["learning_rate"] == "cookbook":
        from tinker_cookbook import hyperparam_utils

        return float(hyperparam_utils.get_lr(run["base_model"]))
    return float(run["learning_rate"])


def estimate(run: dict, budget: Budget) -> dict:
    datums, tokens = build_data(run)
    _per_epoch, steps = schedule(run, len(datums))
    total = tokens * int(run["epochs"])
    return {"n_examples": len(datums), "tokens_per_epoch": tokens, "train_tokens": total, "steps": steps,
            "learning_rate": learning_rate(run), "usd": dollars({"train": total}, budget.prices[run["base_model"]])}


def train(run: dict, confirm_over_cap: bool = False, max_steps: int | None = None, save: bool = True) -> dict | None:
    """Train one adapter. Resumable: rerun the same command and it continues from the last resume point."""
    import tinker
    from tinker_cookbook.supervised.common import compute_mean_nll

    budget = Budget()
    job = f"train-{run['name']}"
    est = estimate(run, budget)
    budget.authorize(job, run["base_model"], est["usd"], confirm_over_cap)
    datums, _ = build_data(run)
    per_epoch, steps = schedule(run, len(datums))
    steps = min(steps, max_steps) if max_steps else steps
    lr0 = est["learning_rate"]
    work = REPO / "outputs" / "tinker_train" / run["name"]
    work.mkdir(parents=True, exist_ok=True)
    state_file = work / "state.json"
    service = tinker.ServiceClient()
    if state_file.exists():
        st = json.loads(state_file.read_text())
        client = service.create_training_client_from_state_with_optimizer(st["path"]).result()
        start = st["step"]
        print(f"[{run['name']}] resuming at step {start} of {steps}")
    else:
        client = service.create_lora_training_client(base_model=run["base_model"], rank=int(run["rank"]), seed=int(run["seed"]),
                                                     user_metadata={"variant_id": run["name"], "project": "first-token-audit"}).result()
        start = 0
    order: list[int] = []
    for epoch in range(int(run["epochs"])):          # the same seeded order on every start, so a resume lines up
        idx = list(range(len(datums)))
        random.Random(int(run["seed"]) + epoch).shuffle(idx)
        order += idx
    bs = int(run["batch_size"])
    t0, last_nll = time.time(), float("nan")
    with open(work / "metrics.jsonl", "a", encoding="utf-8") as log:
        for step in range(start, steps):
            budget.check(run["base_model"])
            epoch, k = divmod(step, per_epoch)
            block = order[epoch * len(datums):(epoch + 1) * len(datums)][k * bs:(k + 1) * bs]
            batch = [datums[i] for i in block]
            lr = lr0 * max(0.0, 1.0 - step / steps) if run["lr_schedule"] == "linear" else lr0
            fwd = client.forward_backward(batch, loss_fn="cross_entropy")
            opt = client.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
            out = fwd.result()
            opt.result()
            n_tok = sum(d.model_input.length for d in batch)
            budget.record(job, run["base_model"], {"train": n_tok})
            last_nll = float(compute_mean_nll([x["logprobs"] for x in out.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in batch]))
            log.write(json.dumps({"step": step, "epoch": epoch, "lr": lr, "n_examples": len(batch), "n_tokens": n_tok,
                                  "train_nll": last_nll, "elapsed_s": round(time.time() - t0, 1)}) + "\n")
            log.flush()
            if step % 10 == 0 or step == steps - 1:
                print(f"[{run['name']}] step {step + 1}/{steps} nll {last_nll:.4f} lr {lr:.2e}", flush=True)
            if save and (step + 1) % int(run["save_every"]) == 0 and step + 1 < steps:
                path = client.save_state("resume", ttl_seconds=7 * 86400, overwrite=True).result().path
                state_file.write_text(json.dumps({"path": path, "step": step + 1}))
    if not save:
        print(f"[{run['name']}] dry run finished after {steps} steps; nothing saved")
        return None
    path = client.save_weights_for_sampler(run["name"], user_metadata={"variant_id": run["name"]}).result().path
    # Sampler weights cannot be downloaded. The final training state can, so it is kept too (60 days), for running
    # the adapter on our own machines with tinker_cookbook.weights.download().
    state_path = client.save_state("final", ttl_seconds=60 * 86400, overwrite=True, user_metadata={"variant_id": run["name"]}).result().path
    record = {"variant_id": run["name"], "model_path": path, "state_path": state_path, "base_model": run["base_model"], "renderer": run["renderer"],
              "rank": run["rank"], "epochs": run["epochs"], "batch_size": bs, "steps": steps, "learning_rate": lr0,
              "lr_schedule": run["lr_schedule"], "n_examples": len(datums), "train_tokens": est["train_tokens"],
              "final_train_nll": last_nll, "seed": run["seed"], "data": run["data"], "subset": run.get("subset"),
              "git_commit": git_commit(), "host": host_name(), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    adapters = json.loads(ADAPTERS.read_text()) if ADAPTERS.exists() else []
    write_json(ADAPTERS, [a for a in adapters if a["variant_id"] != run["name"]] + [record])
    state_file.unlink(missing_ok=True)
    print(f"[{run['name']}] saved {path}; recorded in {Path(ADAPTERS).relative_to(REPO)}")
    return record
