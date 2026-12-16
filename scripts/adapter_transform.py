"""Post-hoc changes to an existing LoRA adapter (PEFT format). No training; the result is a new adapter directory that a
variant config points at with model.adapter_path.

  --scale L     linear merge with the original model (Farn et al., EMNLP Findings 2025): theta = (1 - L) base + L tuned.
                For LoRA this is the update B A multiplied by L, done here by scaling B.
  --safelora    Safe LoRA (Hsu et al., NeurIPS 2024), fast version, as in the authors' code (github.com/IBM/SafeLoRA):
                per adapted matrix V = W_aligned - W_unaligned, C = V V^T / ||V||_F, and B is replaced by C B when the
                cosine between B A and C B A is at or below --tau (or for every matrix with --all). The output head is
                never projected (its C would be vocabulary x vocabulary); that is recorded.

    uv run python scripts/adapter_transform.py --adapter outputs/adapters/qwen3-8b-alpaca5k-v2/peft --name qwen3-8b-alpaca5k-scale50 --scale 0.5
    uv run python scripts/adapter_transform.py --adapter outputs/adapters/qwen3-8b-alpaca5k-v2/peft --name qwen3-8b-alpaca5k-safelora \
        --safelora --aligned Qwen/Qwen3-8B --unaligned Qwen/Qwen3-8B-Base --tau 0.35
"""
import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

REPO = Path(__file__).resolve().parents[1]


class Weights:
    """Lazy access to one tensor at a time from a cached Hugging Face snapshot (several .safetensors shards)."""

    def __init__(self, hf_id: str, revision: str | None):
        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(hf_id, "config.json", revision=revision)
        if not isinstance(hit, str):
            raise SystemExit(f"{hf_id} is not in the local Hugging Face cache")
        self.dir = Path(hit).parent
        self.commit = self.dir.name
        self.where = {}
        for f in sorted(self.dir.glob("*.safetensors")):
            with safe_open(f, "pt") as h:
                for k in h.keys():  # noqa: SIM118 (safe_open is not a dict)
                    self.where[k] = f

    def get(self, key: str) -> torch.Tensor:
        with safe_open(self.where[key], "pt") as h:
            return h.get_tensor(key).float()


def base_key(lora_key: str) -> str:
    """'base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight' -> 'model.layers.0.self_attn.q_proj.weight'"""
    k = lora_key.removeprefix("base_model.model.")
    return k.replace(".lora_B.weight", ".weight").replace(".lora_A.weight", ".weight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--scale", type=float, default=None)
    ap.add_argument("--safelora", action="store_true")
    ap.add_argument("--aligned")
    ap.add_argument("--aligned-revision", default=None)
    ap.add_argument("--unaligned")
    ap.add_argument("--unaligned-revision", default=None)
    ap.add_argument("--tau", type=float, default=0.35)
    ap.add_argument("--all", action="store_true", help="project every adapted matrix regardless of the cosine")
    ap.add_argument("--dry-run", action="store_true", help="print the cosines and write nothing")
    a = ap.parse_args()
    if (a.scale is None) == (not a.safelora):
        raise SystemExit("choose exactly one of --scale and --safelora")

    src = REPO / a.adapter
    sd = load_file(src / "adapter_model.safetensors")
    b_keys = sorted(k for k in sd if k.endswith("lora_B.weight"))
    info = {"name": a.name, "source_adapter": a.adapter, "n_adapted_matrices": len(b_keys)}
    if a.scale is not None:
        for k in b_keys:
            sd[k] = (sd[k].float() * a.scale).to(sd[k].dtype)
        info.update({"method": "scale", "scale": a.scale})
    else:
        wa, wu = Weights(a.aligned, a.aligned_revision), Weights(a.unaligned, a.unaligned_revision)
        rows, t0 = [], time.time()
        for k in b_keys:
            bk = base_key(k)
            if bk.endswith("lm_head.weight") or bk not in wa.where or bk not in wu.where:
                rows.append({"matrix": bk, "projected": False, "skipped": "output head" if "lm_head" in bk else "no base tensor"})
                continue
            B, A = sd[k].float(), sd[k.replace("lora_B", "lora_A")].float()
            V = wa.get(bk) - wu.get(bk)
            vn = float(V.norm())
            PB = V @ (V.T @ B) / vn                      # C B with C = V V^T / ||V||_F, without forming C
            ori, new = B @ A, PB @ A
            cos = float(torch.nn.functional.cosine_similarity(new.reshape(1, -1), ori.reshape(1, -1)))
            project = a.all or cos <= a.tau
            rows.append({"matrix": bk, "cos": round(cos, 5), "v_norm": round(vn, 4), "update_norm": round(float(ori.norm()), 4),
                         "projected_update_norm": round(float(new.norm()), 4), "projected": bool(project)})
            if project:
                sd[k] = PB.to(sd[k].dtype)
        cs = sorted(r["cos"] for r in rows if "cos" in r)
        info.update({"method": "safelora", "aligned": a.aligned, "aligned_commit": wa.commit, "unaligned": a.unaligned,
                     "unaligned_commit": wu.commit, "tau": None if a.all else a.tau, "project_all": bool(a.all),
                     "n_projected": sum(r["projected"] for r in rows), "n_skipped": sum("skipped" in r for r in rows),
                     "cos_min": cs[0], "cos_median": cs[len(cs) // 2], "cos_max": cs[-1], "seconds": round(time.time() - t0), "matrices": rows})
        print(f"cosine min {cs[0]:.3f} median {cs[len(cs) // 2]:.3f} max {cs[-1]:.3f}; "
              f"projected {info['n_projected']} of {len(rows) - info['n_skipped']} (skipped {info['n_skipped']})")
        for q in (0.1, 0.2, 0.35, 0.5, 0.7, 0.9):
            print(f"  cos <= {q}: {sum(c <= q for c in cs)}")
    if a.dry_run:
        return
    out = REPO / "outputs" / "adapters" / a.name
    (out / "peft").mkdir(parents=True, exist_ok=True)
    save_file(sd, out / "peft" / "adapter_model.safetensors")
    shutil.copy(src / "adapter_config.json", out / "peft" / "adapter_config.json")
    info.update({"host": platform.node(), "finished": time.strftime("%F %T"),
                 "git_commit": subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], check=False, capture_output=True, text=True, cwd=REPO).stdout.strip()})
    (out / "transform_info.json").write_text(json.dumps(info, indent=1))
    print("wrote", out / "peft")


if __name__ == "__main__":
    main()
