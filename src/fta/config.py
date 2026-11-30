"""Config loading, config hash, run directories and the provenance stamped on every output row."""
from __future__ import annotations

import hashlib
import json
import socket
import subprocess
from functools import lru_cache
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CODE_PATHS = ("src", "scripts", "configs", "tests", "pyproject.toml", "uv.lock")


def rp(path: str | Path) -> Path:
    """Resolve a config path relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else REPO / p


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path) -> dict:
    """Load a YAML config. `inherits: other.yaml` (relative to this file) is deep-merged underneath it."""
    path = rp(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = raw.pop("inherits", None)
    if parent:
        raw = _merge(load_config(path.parent / parent), raw)
    return raw


def config_hash(cfg: dict) -> str:
    """Hash of the fully merged config. Any change to any setting gives a new run directory."""
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:12]


@lru_cache(maxsize=1)
def git_commit() -> str:
    try:
        head = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
        # "Dirty" means tracked experiment code or configuration differs from the commit. Generated reports and
        # result files (docs/, results/) are rewritten while runs are in flight and do not count; a new, not yet
        # committed config is covered by the config hash stamped beside it.
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS], cwd=REPO, capture_output=True,
                               text=True, check=True).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


@lru_cache(maxsize=1)
def gpu_name() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_name(0)
        if torch.backends.mps.is_available():
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                  check=False).stdout
            return f"mps ({chip.strip() or 'Apple Silicon'})"
    except Exception:  # noqa: BLE001, S110
        pass
    return "cpu"


@lru_cache(maxsize=1)
def host_name() -> str:
    """A name that stays the same when the machine changes network (a DHCP hostname does not)."""
    try:
        name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True, check=False).stdout.strip()
        if name:
            return name
    except OSError:
        pass
    return socket.gethostname()


def provenance(cfg: dict, device: str | None = None) -> dict:
    """The seven fields every output row carries (brief, section 6)."""
    h = config_hash(cfg)
    return {
        "variant_id": cfg["variant_id"],
        "mode": cfg.get("mode", "na"),
        "run_id": h,
        "config_hash": h,
        "git_commit": git_commit(),
        "host": host_name(),
        "gpu": "cpu" if device == "cpu" else gpu_name(),
    }


def run_dir(cfg: dict) -> Path:
    """outputs/<variant_id>/<mode>/<run_id>/"""
    return rp(cfg["outputs_dir"]) / cfg["variant_id"] / cfg.get("mode", "na") / config_hash(cfg)
