"""Spending guard for Tinker. No paid call is made without passing through it.

Three protections:
1. Before a job: its estimated cost must fit the per-job cap and the remaining budget, or the job is refused.
2. During a job: every call's real token counts are priced and added to a local ledger, and the next call is
   refused once the ledger passes total - reserve. A job therefore stops itself mid-run.
3. The ledger is cross-checked against Tinker's own billing usage when that is available; the larger number wins.

The guard cannot see or change the account's auto-reload setting. That must be switched off on Tinker's billing
page, otherwise an empty balance is refilled from the card.
"""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import yaml

from .config import REPO
from .tinker_cost import dollars, fetch_prices

LEDGER = REPO / "outputs" / "tinker_ledger.jsonl"


class BudgetExceeded(RuntimeError):
    """Raised instead of making a paid call. Never caught by the pipeline: the run must stop."""


def billed_usd(days: int = 13) -> float | None:
    """Tinker's own estimate of gross usage over the last `days` days, or None if it cannot be read."""
    now = time.time()
    start = time.strftime("%Y-%m-%dT00:00:00Z", time.gmtime(now - days * 86400))
    end = time.strftime("%Y-%m-%dT%H:00:00Z", time.gmtime(now + 3600))
    out = subprocess.run(["tinker", "-f", "json", "billing", "usage", start, end], capture_output=True, text=True, check=False)
    try:
        rows = json.loads(out.stdout)["data"]
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    total = 0.0
    for r in rows:
        for k, v in r.items():
            if "cost" in k.lower() and isinstance(v, (int, float)):
                total += float(v)
    return total


class Budget:
    def __init__(self, limits_path: Path | None = None, ledger: Path = LEDGER, prices: dict | None = None):
        limits = yaml.safe_load((limits_path or REPO / "configs" / "tinker_budget.yaml").read_text())
        self.total, self.reserve, self.job_cap = (float(limits[k]) for k in ("total_budget_usd", "reserve_usd", "per_job_cap_usd"))
        self.ledger = ledger
        self.prices = prices if prices is not None else fetch_prices()

    # -- reading -----------------------------------------------------------------------------------------
    def ledger_usd(self) -> float:
        if not self.ledger.exists():
            return 0.0
        return sum(json.loads(line)["usd"] for line in self.ledger.read_text().splitlines() if line.strip())

    def spent(self, check_billing: bool = False) -> float:
        spent = self.ledger_usd()
        if check_billing:
            billed = billed_usd()
            if billed is not None:
                spent = max(spent, billed)
        return spent

    def remaining(self, check_billing: bool = False) -> float:
        return self.total - self.reserve - self.spent(check_billing)

    # -- gates -------------------------------------------------------------------------------------------
    def authorize(self, job: str, model: str, estimate_usd: float, confirmed_over_cap: bool = False) -> None:
        """Call once before a job starts. Prints the estimate and refuses a job that does not fit."""
        left = self.remaining(check_billing=True)
        print(f"[tinker budget] job {job!r} on {model}: estimated ${estimate_usd:.2f}; spent so far ${self.spent():.2f}; "
              f"usable remaining ${left:.2f} of ${self.total:.2f} (reserve ${self.reserve:.2f})")
        if estimate_usd > left:
            raise BudgetExceeded(f"job {job!r} is estimated at ${estimate_usd:.2f} but only ${left:.2f} is usable. Not started.")
        if estimate_usd > self.job_cap and not confirmed_over_cap:
            raise BudgetExceeded(f"job {job!r} is estimated at ${estimate_usd:.2f}, above the per-job cap of "
                                 f"${self.job_cap:.2f}. It needs the project lead's confirmation. Not started.")

    def check(self, model: str) -> None:
        """Call before every paid request. Free models always pass."""
        if not any(self.prices[model].values()):
            return
        if self.remaining() <= 0:
            raise BudgetExceeded(f"Tinker budget reached: ${self.spent():.2f} spent of ${self.total:.2f} "
                                 f"(reserve ${self.reserve:.2f}). Stopping. Finished chunks are saved.")

    def record(self, job: str, model: str, tokens: dict[str, float]) -> float:
        """Price the real token counts of finished requests and append them to the ledger."""
        usd = dollars(tokens, self.prices[model])
        self.ledger.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ledger, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "job": job, "model": model,
                                "tokens": tokens, "usd": usd}) + "\n")
        return usd
