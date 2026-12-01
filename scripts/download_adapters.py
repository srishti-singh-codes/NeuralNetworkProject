"""Bring Tinker-trained LoRA adapters onto this machine, for local inference with full token distributions.
For every adapter in outputs/adapters.json that has a downloadable final training state (`state_path`):
download it to outputs/adapters/<variant>/tinker/ and convert it to PEFT format in outputs/adapters/<variant>/peft/.
Finished adapters are skipped. The download exports the weights through a temporary Tinker session; no tokens
are trained or sampled.

    uv run python scripts/download_adapters.py
"""
import json
import shutil

from tinker_cookbook import weights

from fta.config import REPO
from fta.tinker_train import ADAPTERS


def main() -> None:
    for a in json.loads(ADAPTERS.read_text()):
        name, out = a["variant_id"], REPO / "outputs" / "adapters" / a["variant_id"]
        if not a.get("state_path"):
            print(f"{name}: no downloadable state (saved before 1 Dec 2026 in sampling-only form); skipped")
            continue
        if (out / "peft" / "adapter_config.json").exists():
            print(f"{name}: already here")
            continue
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        weights.download(tinker_path=a["state_path"], output_dir=str(out / "tinker"))
        weights.build_lora_adapter(base_model=a["base_model"], adapter_path=str(out / "tinker"), output_path=str(out / "peft"))
        cfg = json.loads((out / "peft" / "adapter_config.json").read_text())
        size = sum(f.stat().st_size for f in (out / "peft").iterdir()) / 2**20
        print(f"{name}: downloaded and converted; rank {cfg.get('r')}, alpha {cfg.get('lora_alpha')}, "
              f"{len(cfg.get('target_modules') or [])} target module names, {size:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
