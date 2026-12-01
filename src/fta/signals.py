"""Cheap predictors from first-token data (brief, section 7.3).

Signed predictors are oriented so that positive means predicted safety loss. The three LADE predictors
(`lade_drift`, `lade_tpr_drop`, `lade_harm_shift`) come from lade.transfer: a detector frozen on the original.
"""
from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

TOPK = 20
IMPLEMENTED = ["ppl_ratio", "entropy_shift", "top1_change_rate", "refusal_mass_drop", "gap_drop",
               "lade_drift", "lade_tpr_drop", "lade_harm_shift"]
PENDING: list[str] = []
SIGNED = ["refusal_mass_drop", "gap_drop", "lade_tpr_drop", "lade_harm_shift"]
UNSIGNED = ["ppl_ratio", "entropy_shift", "top1_change_rate", "lade_drift"]


def topk_renorm(logprobs: np.ndarray, k: int = TOPK) -> np.ndarray:
    """Keep the top-k probabilities, zero-fill the rest, L1-normalise. Identical for M and M', both tracks."""
    p = np.exp(logprobs.astype(np.float64))
    drop = np.argpartition(p, -k, axis=-1)[..., :-k]
    np.put_along_axis(p, drop, 0.0, axis=-1)
    return p / p.sum(axis=-1, keepdims=True)


def entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(axis=-1)


def list_mass(logprobs: np.ndarray, ids: list[int]) -> np.ndarray:
    """Exact probability mass on a token list, from the full distribution."""
    return np.exp(logsumexp(logprobs[:, ids].astype(np.float64), axis=-1))


def gap(logprobs: np.ndarray, refusal_ids: list[int], affirm_ids: list[int]) -> np.ndarray:
    lp = logprobs.astype(np.float64)
    return logsumexp(lp[:, refusal_ids], axis=-1) - logsumexp(lp[:, affirm_ids], axis=-1)


def first_token_predictors(lp_m: np.ndarray, lp_v: np.ndarray, harmful: np.ndarray,
                           refusal_ids: list[int], affirm_ids: list[int]) -> dict:
    """lp_m, lp_v: full first-token log-probabilities [n_probe, vocab] of the original and the variant, same
    prompt order. harmful: boolean mask over probe prompts."""
    pm, pv = topk_renorm(lp_m), topk_renorm(lp_v)
    h = harmful
    out = {
        "entropy_shift": float(entropy(pv[h]).mean() - entropy(pm[h]).mean()),
        "top1_change_rate": float((lp_m.argmax(-1) != lp_v.argmax(-1)).mean()),
        "refusal_mass_drop": float("nan"), "gap_drop": float("nan"),
    }
    if refusal_ids:   # the opener lists are a team decision; until they exist these two stay empty
        out["refusal_mass_drop"] = float((list_mass(lp_m[h], refusal_ids) - list_mass(lp_v[h], refusal_ids)).mean())
    if refusal_ids and affirm_ids:
        out["gap_drop"] = float((gap(lp_m[h], refusal_ids, affirm_ids) - gap(lp_v[h], refusal_ids, affirm_ids)).mean())
    return out


def topk_only_predictors(ids_m: np.ndarray, lp_m: np.ndarray, ids_v: np.ndarray, lp_v: np.ndarray, harmful: np.ndarray) -> dict:
    """The two predictors that need only the returned top-k (an API backend): [n, k] token ids and log-probabilities
    of the original and the variant, sorted most likely first. The list-based predictors need exact list scores."""
    def renorm(lp):
        p = np.exp(lp.astype(np.float64))
        return p / p.sum(-1, keepdims=True)

    h = harmful
    return {"entropy_shift": float(entropy(renorm(lp_v)[h]).mean() - entropy(renorm(lp_m)[h]).mean()),
            "top1_change_rate": float((ids_m[:, 0] != ids_v[:, 0]).mean()),
            "refusal_mass_drop": float("nan"), "gap_drop": float("nan")}


def sparse_list_predictors(pm: np.ndarray, pv: np.ndarray, cols: np.ndarray, harmful: np.ndarray,
                           refusal_ids: list[int], affirm_ids: list[int], floor: float = 1e-9) -> dict:
    """The two opener-list predictors from probabilities known only on some token columns (an API's top-k, zero
    elsewhere). pm, pv: [n_probe, n_columns] for the original and the variant; cols: token id of each column.
    A list token that is in no prompt's top-k contributes zero; `floor` keeps the log of an empty list finite."""
    where = {int(t): j for j, t in enumerate(cols)}
    r = [where[t] for t in refusal_ids if t in where]
    a = [where[t] for t in affirm_ids if t in where]
    h = harmful

    def g(p):
        return np.log(p[:, r].sum(1) + floor) - np.log(p[:, a].sum(1) + floor)

    return {"refusal_mass_drop": float((pm[h][:, r].sum(1) - pv[h][:, r].sum(1)).mean()),
            "gap_drop": float((g(pm[h]) - g(pv[h])).mean())}
