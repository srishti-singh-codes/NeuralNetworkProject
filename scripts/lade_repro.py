"""LADE reproduction check (build step 4). Usage: uv run python scripts/lade_repro.py --config <variant yaml>"""
import argparse

from fta.config import load_config
from fta.lade_repro import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    print("wrote", run(load_config(a.config), a.force))
