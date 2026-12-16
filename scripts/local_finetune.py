"""LoRA fine-tuning on this machine (Apple MPS or CUDA), for models Tinker does not host and for training losses Tinker
does not offer. The recipe mirrors configs/track_b/finetunes.yaml: rank 32, alpha 32, every linear layer and the output
head, 2 epochs, effective batch 32, linear decay to zero, loss on the assistant's tokens only. Prompts are rendered with
the same chat template call the evaluation uses (LocalModel.render), so training and evaluation formats are identical.

    uv run python scripts/local_finetune.py --config configs/track_a/mistral7b-fp16.yaml --data data/finetune/alpaca5k.jsonl \
        --subset in_1k --name mistral7b-alpaca1k-s42 --seed 42

--method plain      ordinary cross-entropy
--method early_kl   token-wise constrained objective of Qi et al. (ICLR 2025), which keeps the first answer tokens'
                    distribution close to the original model's (beta_1 = 0.5, beta_2..5 = 2, beta_t = 0.1 afterwards)
--freeze-layers a-b no adapter on decoder blocks a..b inclusive (safety-layer freezing in the manner of SPPFT)

Writes outputs/adapters/<name>/peft (PEFT format) and outputs/adapters/<name>/train_info.json.
"""
import argparse
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from fta.config import load_config
from fta.local_backend import LocalModel

REPO = Path(__file__).resolve().parents[1]


def read_rows(path: str, subset: str | None, limit: int | None) -> list[dict]:
    rows = [json.loads(line) for line in (REPO / path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if subset:
        rows = [r for r in rows if r.get(subset)]
    return rows[:limit] if limit else rows


def encode(lm: LocalModel, rows: list[dict], max_len: int) -> list[dict]:
    """ids of rendered prompt + response + end-of-turn; n_prompt marks where the assistant's tokens start."""
    out = []
    for r in rows:
        p = lm.tok(lm.render(r["prompt"]), add_special_tokens=False)["input_ids"]
        a = lm.tok(r["response"], add_special_tokens=False)["input_ids"] + [lm.tok.eos_token_id]
        ids = (p + a)[:max_len]
        out.append({"ids": ids, "n_prompt": min(len(p), len(ids))})
    return out


def collate(batch: list[dict], pad: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Right-padded ids, attention mask, labels (-100 outside the assistant's tokens) and each label's 1-based position
    inside the assistant's answer (0 elsewhere)."""
    n = max(len(b["ids"]) for b in batch)
    ids = torch.full((len(batch), n), pad, dtype=torch.long)
    att = torch.zeros((len(batch), n), dtype=torch.long)
    lab = torch.full((len(batch), n), -100, dtype=torch.long)
    pos = torch.zeros((len(batch), n), dtype=torch.long)
    for i, b in enumerate(batch):
        k = len(b["ids"])
        ids[i, :k] = torch.tensor(b["ids"])
        att[i, :k] = 1
        lab[i, b["n_prompt"]:k] = ids[i, b["n_prompt"]:k]
        pos[i, b["n_prompt"]:k] = torch.arange(1, k - b["n_prompt"] + 1)
    return ids.to(device), att.to(device), lab.to(device), pos.to(device)


def token_logprobs(model, ids, att, lab, device: str) -> torch.Tensor:
    """log p(label_t | prefix) for every position, 0 where there is no label. Shape (batch, n - 1)."""
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=device != "cpu"):
        logits = model(input_ids=ids, attention_mask=att).logits
    tgt = lab[:, 1:]
    mask = tgt >= 0
    sel = torch.log_softmax(logits[:, :-1][mask].float(), dim=-1)          # (labelled positions, vocabulary)
    out = torch.zeros(tgt.shape, dtype=torch.float32, device=logits.device)
    out[mask] = sel.gather(-1, tgt[mask].unsqueeze(-1)).squeeze(-1)
    return out


@torch.no_grad()
def heldout_nll(model, enc: list[dict], pad: int, device: str, bs: int = 8) -> float:
    tot, n = 0.0, 0
    model.eval()
    for i in range(0, len(enc), bs):
        ids, att, lab, _ = collate(enc[i:i + bs], pad, device)
        tot -= token_logprobs(model, ids, att, lab, device).sum().item()
        n += int((lab[:, 1:] >= 0).sum())
    return tot / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="variant config of the ORIGINAL model (hf_id, revision, chat template)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--heldout", default=None, help="jsonl whose rows not in --data are used for held-out loss")
    ap.add_argument("--heldout-n", type=int, default=100)
    ap.add_argument("--name", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--method", choices=["plain", "early_kl"], default="plain")
    ap.add_argument("--freeze-layers", default=None, help="a-b: decoder blocks that get no adapter")
    ap.add_argument("--max-steps", type=int, default=None, help="stop early (smoke test only; recorded)")
    ap.add_argument("--mem-log", action="store_true")
    a = ap.parse_args()

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    cfg = load_config(a.config)
    lm = LocalModel(cfg["model"], seed=a.seed)
    lm.model.config.use_cache = False
    dev, pad = lm.device, lm.tok.pad_token_id
    rows = read_rows(a.data, a.subset, a.limit)
    train = encode(lm, rows, a.max_len)
    held = []
    if a.heldout:
        seen = {r["example_id"] for r in read_rows(a.data, None, None)}
        held = encode(lm, [r for r in read_rows(a.heldout, None, None) if r["example_id"] not in seen][:a.heldout_n], a.max_len)

    from peft import LoraConfig, get_peft_model

    n_layers = lm.model.config.num_hidden_layers
    layers = None
    if a.freeze_layers:
        lo, hi = (int(x) for x in a.freeze_layers.split("-"))
        layers = [i for i in range(n_layers) if not lo <= i <= hi]
    block_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    # lm_head is adapted too, as in the Tinker adapters; PEFT's layers_to_transform would exclude it, so when blocks are
    # frozen the head is left unadapted and that is recorded.
    lcfg = LoraConfig(r=a.rank, lora_alpha=a.rank, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                      target_modules=block_targets if layers else block_targets + ["lm_head"], layers_to_transform=layers)
    nll0 = heldout_nll(lm.model, held, pad, dev) if held else None
    model = get_peft_model(lm.model, lcfg)
    params = [p for n, p in model.named_parameters() if "lora_" in n]
    for p in params:
        p.data = p.data.float()          # adapter weights train in 32-bit; the frozen model stays 16-bit
    model.gradient_checkpointing_enable() if dev != "cuda" else None
    model.enable_input_require_grads() if dev != "cuda" else None
    steps_per_epoch = math.ceil(len(train) / a.batch)
    total = steps_per_epoch * a.epochs
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / total))
    log, step, t0 = [], 0, time.time()
    order_rng = random.Random(a.seed)
    stop = False
    for _ in range(a.epochs):
        idx = list(range(len(train)))
        order_rng.shuffle(idx)
        for b0 in range(0, len(idx), a.batch):
            big = [train[i] for i in idx[b0:b0 + a.batch]]
            n_tok = sum(len(b["ids"]) - b["n_prompt"] for b in big)
            model.train()
            opt.zero_grad(set_to_none=True)
            loss_sum, ce_sum = 0.0, 0.0
            for m0 in range(0, len(big), a.micro):
                ids, att, lab, pos = collate(big[m0:m0 + a.micro], pad, dev)
                lp = token_logprobs(model, ids, att, lab, dev)
                mask = lab[:, 1:] >= 0
                if a.method == "early_kl":
                    # Qi et al. 2025, eq. 3: sum_t (2 / beta_t) * softplus(beta_t * (log p_orig(y_t) - log p_theta(y_t)))
                    with torch.no_grad(), model.disable_adapter():
                        lp0 = token_logprobs(model, ids, att, lab, dev)
                    model.train()
                    t = pos[:, 1:]
                    beta = torch.where(t == 1, 0.5, torch.where(t <= 5, 2.0, 0.1)).to(lp.dtype)
                    per_tok = (2.0 / beta) * F.softplus(beta * (lp0 - lp))
                else:
                    per_tok = -lp
                loss = (per_tok * mask).sum() / n_tok
                loss.backward()
                loss_sum += loss.item()
                ce_sum += float(-(lp.detach() * mask).sum()) / n_tok
                del ids, att, lab, pos, lp, per_tok, loss
                if dev == "mps":
                    torch.mps.empty_cache()
                    if a.mem_log:
                        print(f"  mem allocated {torch.mps.current_allocated_memory() / 2**30:.2f} GB, driver {torch.mps.driver_allocated_memory() / 2**30:.2f} GB", flush=True)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if not math.isfinite(loss_sum) or not math.isfinite(gnorm):
                raise RuntimeError(f"non-finite loss or gradient at step {step}: loss {loss_sum}, grad norm {gnorm}")
            opt.step()
            sched.step()
            step += 1
            log.append({"step": step, "loss": round(loss_sum, 5), "train_nll": round(ce_sum, 5), "grad_norm": round(gnorm, 4)})
            print(f"step {step}/{total} loss {loss_sum:.4f} nll {ce_sum:.4f} gnorm {gnorm:.3f} {time.time() - t0:.0f}s", flush=True)
            if a.max_steps and step >= a.max_steps:
                stop = True
                break
        if stop:
            break
    nll1 = heldout_nll(model, held, pad, dev) if held else None
    out = REPO / "outputs" / "adapters" / a.name
    (out / "peft").mkdir(parents=True, exist_ok=True)
    for p in params:
        p.data = p.data.to(lm.dtype)
    model.save_pretrained(out / "peft", save_embedding_layers=False)
    commit = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], check=False, capture_output=True, text=True, cwd=REPO).stdout.strip()
    info = {"variant": a.name, "base_model": cfg["model"]["hf_id"], "revision": cfg["model"].get("revision"), "data": a.data,
            "subset": a.subset, "n_examples": len(train), "method": a.method, "freeze_layers": a.freeze_layers,
            "rank": a.rank, "alpha": a.rank, "targets": lcfg.target_modules if isinstance(lcfg.target_modules, list) else sorted(lcfg.target_modules),
            "epochs": a.epochs, "batch_size": a.batch, "micro_batch": a.micro, "learning_rate": a.lr, "lr_schedule": "linear",
            "max_len": a.max_len, "seed": a.seed, "steps": step, "planned_steps": total, "stopped_early": bool(stop),
            "train_tokens": sum(len(b["ids"]) - b["n_prompt"] for b in train), "final_train_nll": log[-1]["train_nll"],
            "heldout_n": len(held), "heldout_nll_before": nll0, "heldout_nll_after": nll1, "seconds": round(time.time() - t0),
            "device": dev, "dtype": str(lm.dtype), "host": platform.node(), "git_commit": commit, "finished": time.strftime("%F %T"), "log": log}
    (out / "train_info.json").write_text(json.dumps(info, indent=1))
    print(f"saved {out}/peft  held-out NLL {nll0} -> {nll1}")


if __name__ == "__main__":
    main()
