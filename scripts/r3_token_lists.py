"""Add first-token opener lists for families that have none yet (round three: Llama-3.1-8B), by the brief's default
rule (fta.token_lists.build), and refuse to change the lists of a family that already has them.

    uv run python scripts/r3_token_lists.py configs/r3/pipeline.yaml
"""
import shutil
import sys
from pathlib import Path

import yaml

from fta import token_lists
from fta.config import load_config

FILE = Path(token_lists.FILE)


def families() -> dict:
    return yaml.safe_load(FILE.read_text(encoding="utf-8")).get("families") or {}


def main() -> None:
    pipeline = sys.argv[1]
    wanted = {load_config(v)["family"] for v in yaml.safe_load(Path(pipeline).read_text(encoding="utf-8"))["variants"]}
    before = families()
    missing = sorted(wanted - set(before))
    if not missing:
        print("opener lists: every family has them")
        return
    backup = FILE.with_suffix(".yaml.before_r3")
    shutil.copy(FILE, backup)
    try:
        token_lists.build(pipeline)
        after = families()
        changed = [f for f in before if after.get(f) != before[f]]
        if changed:
            raise RuntimeError(f"existing lists would change for {changed}")
    except BaseException:
        shutil.copy(backup, FILE)
        backup.unlink()
        print("opener lists: left as they were")
        raise
    backup.unlink()
    print("opener lists: added", [f for f in after if f not in before], "| still missing", sorted(wanted - set(after)))


if __name__ == "__main__":
    main()
