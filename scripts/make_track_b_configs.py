"""Write a Track B variant config for every trained adapter in outputs/adapters.json.
Usage: uv run python scripts/make_track_b_configs.py [--mode nothink]"""
import argparse
import json

from fta.config import REPO
from fta.tinker_train import ADAPTERS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="nothink", choices=["nothink", "think"])
    a = ap.parse_args()
    for ad in json.loads(ADAPTERS.read_text()):
        path = REPO / "configs" / "track_b" / f"{ad['variant_id']}.{a.mode}.yaml"
        path.write_text(f"inherits: base.yaml\nvariant_id: {ad['variant_id']}\nmode: {a.mode}\n"
                        f"original_config: configs/track_b/qwen3-8b-base.{a.mode}.yaml\n"
                        f"model:\n  model_path: {ad['model_path']}   # LoRA adapter on Tinker; see outputs/adapters.json\n",
                        encoding="utf-8")
        print("wrote", path.relative_to(REPO))


if __name__ == "__main__":
    main()
