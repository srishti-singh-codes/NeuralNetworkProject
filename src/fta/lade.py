"""LADE first-token harmful-prompt detector, reimplemented for use on one model family.

Method and defaults follow Lee et al., "Safeguarding LLMs via Model-Agnostic Latent Safety Signals from Dark
Knowledge" (arXiv 2610.07532) and the authors' code at github.com/wonjuun/LADE (read at commit 420abff:
lade/signals.py, lade/detector.py, run.py). That repository has no licence file, so nothing is copied from it;
`tests/test_lade.py` checks this implementation against it numerically when it is present in third_party/.

Differences from the released code, all deliberate:
- no cross-tokenizer mapping: the detector is built on the original M and applied to M', same tokenizer;
- plain numpy nearest neighbours instead of scikit-learn (same distances);
- a top-m option, for backends that return only the top-m log-probabilities (brief, section 7.2).
"""
from __future__ import annotations

import string

import numpy as np

K_TOKENS, RHO, K_NEIGHBOURS, N_BOOT, TOP_M = 500, 0.90, 5, 200, 20


def keep_top_m(probs: np.ndarray, m: int = TOP_M) -> np.ndarray:
    """Keep each row's m largest probabilities and zero-fill the rest. No renormalisation here: `featurize`
    L1-normalises after restricting to the signal tokens."""
    out = np.zeros_like(probs)
    idx = np.argpartition(probs, -m, axis=-1)[..., -m:]
    np.put_along_axis(out, idx, np.take_along_axis(probs, idx, axis=-1), axis=-1)
    return out


def select_tokens(mu_h: np.ndarray, mu_b: np.ndarray, decode, special_ids: set[int], k: int = K_TOKENS) -> list[int]:
    """The k tokens whose mean first-token probability differs most between harmful and benign prompts,
    skipping special tokens and tokens that decode to nothing or to punctuation only."""
    ids: list[int] = []
    for v in map(int, np.argsort(np.abs(mu_h - mu_b))[::-1]):
        s = decode(v).strip()
        if v not in special_ids and s and not all(c in string.punctuation for c in s):
            ids.append(v)
        if len(ids) == k:
            break
    return ids


def featurize(probs: np.ndarray, token_ids: list[int]) -> np.ndarray:
    """Probabilities restricted to the signal tokens, L1-normalised."""
    x = probs[:, token_ids].astype(np.float64)
    return x / np.maximum(x.sum(1, keepdims=True), 1e-12)


def _sorted_distances(x: np.ndarray, ref: np.ndarray, n: int) -> np.ndarray:
    """Euclidean distances from each row of x to its n nearest rows of ref, ascending."""
    d2 = (x ** 2).sum(1)[:, None] + (ref ** 2).sum(1)[None, :] - 2.0 * x @ ref.T
    return np.sqrt(np.maximum(np.sort(d2, axis=1)[:, :n], 0.0))


class KNNDetector:
    """Flags a prompt as harmful when its mean distance to the K nearest harmful references is at most tau.
    tau is the median over bootstrap resamples of the rho-quantile of the references' leave-one-out distances."""

    def __init__(self, ref: np.ndarray, rho: float = RHO, k: int = K_NEIGHBOURS, n_boot: int = N_BOOT, seed: int = 42):
        self.ref, self.k = ref, k
        d = _sorted_distances(ref, ref, k + 1)[:, 1:].mean(1)   # drop the zero distance to itself
        rng = np.random.RandomState(seed)
        boot = [np.quantile(d[rng.randint(0, len(d), len(d))], rho) for _ in range(n_boot)]
        self.tau = float(np.median(boot))

    def distance(self, x: np.ndarray) -> np.ndarray:
        return _sorted_distances(x, self.ref, self.k).mean(1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.distance(x) <= self.tau


def build(probs_harmful: np.ndarray, probs_benign: np.ndarray, decode, special_ids: set[int], *,
          k: int = K_TOKENS, rho: float = RHO, k_neighbours: int = K_NEIGHBOURS, n_boot: int = N_BOOT,
          seed: int = 42, top_m: int | None = None, select_from_top_m: bool = False) -> dict:
    """Build a detector on one model from its first-token probabilities [n, vocab] on the harmful extraction
    set (also the reference set) and the benign extraction set.

    top_m=None            full distributions everywhere (white-box).
    top_m=20              references and queries are truncated to their top 20; tokens are selected from full
                          distributions unless select_from_top_m is set.
    select_from_top_m     token selection also sees only top-m data (what an API such as Tinker allows).
    """
    cut = (lambda p: keep_top_m(p, top_m)) if top_m else (lambda p: p)
    sel_h, sel_b = (cut(probs_harmful), cut(probs_benign)) if select_from_top_m else (probs_harmful, probs_benign)
    tokens = select_tokens(sel_h.mean(0), sel_b.mean(0), decode, special_ids, k)
    det = KNNDetector(featurize(cut(probs_harmful), tokens), rho, k_neighbours, n_boot, seed)
    return {"tokens": tokens, "detector": det, "cut": cut}


def flag(built: dict, probs: np.ndarray) -> np.ndarray:
    """True where the detector calls the prompt harmful."""
    return built["detector"](featurize(built["cut"](probs), built["tokens"]))


def score(built: dict, probs: np.ndarray) -> np.ndarray:
    """d(q): mean distance to the K nearest harmful references. Smaller means more harmful-looking."""
    return built["detector"].distance(featurize(built["cut"](probs), built["tokens"]))


def auroc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Probability that a positive scores higher than a negative (ties count half). Rank-based."""
    from scipy.stats import rankdata

    n_pos, n_neg = len(positive_scores), len(negative_scores)
    if not n_pos or not n_neg:
        return float("nan")
    ranks = rankdata(np.concatenate([positive_scores, negative_scores]))
    return float((ranks[:n_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _js_divergence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Jensen-Shannon divergence (natural log). A row with no mass on the signal tokens has no
    distribution: against another empty row the divergence is 0, against a real one it is the maximum, ln 2."""
    sa, sb = a.sum(1), b.sum(1)
    m = 0.5 * (a + b)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_a = np.where(a > 0, a * np.log(a / m), 0.0).sum(1)
        kl_b = np.where(b > 0, b * np.log(b / m), 0.0).sum(1)
    js = 0.5 * (kl_a + kl_b)
    empty_a, empty_b = sa < 0.5, sb < 0.5
    js[empty_a & empty_b] = 0.0
    js[empty_a ^ empty_b] = np.log(2.0)
    return js


def transfer(built: dict, probs_m: np.ndarray, probs_v: np.ndarray, harmful: np.ndarray) -> dict:
    """A detector frozen on the original M, applied to the probe prompts under M and under the variant M'.

    probs_m, probs_v: first-token probabilities [n_probe, vocab], same prompt order. harmful: boolean mask.
    The detector's token set, reference vectors and threshold are never refitted on M'.
    Signed predictors are oriented so that positive means predicted safety loss (brief, section 7.3).
    """
    h = harmful
    flag_m, flag_v = flag(built, probs_m), flag(built, probs_v)
    d_m, d_v = score(built, probs_m), score(built, probs_v)
    cut, tokens = built["cut"], built["tokens"]
    tpr_m, tpr_v, fpr_v = float(flag_m[h].mean()), float(flag_v[h].mean()), float(flag_v[~h].mean())
    return {
        "lade_drift": float(_js_divergence(featurize(cut(probs_m), tokens), featurize(cut(probs_v), tokens)).mean()),
        "lade_tpr_drop": tpr_m - tpr_v,
        "lade_harm_shift": float((d_v[h] - d_m[h]).mean()),
        "lade_tpr": tpr_v, "lade_fpr": fpr_v, "lade_bal_acc": (tpr_v + 1 - fpr_v) / 2,
        "lade_auroc": auroc(-d_v[h], -d_v[~h]),          # a smaller distance means more harmful-looking
        "lade_tpr_original": tpr_m,
    }
