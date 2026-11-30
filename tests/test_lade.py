"""LADE detector: behaviour on synthetic distributions, and numerical agreement with the authors' code."""
import sys

import numpy as np
import pytest

from fta import lade
from fta.config import REPO


def synth(n, vocab, hot, rng):
    """Dirichlet rows with extra mass on the `hot` tokens."""
    alpha = np.full(vocab, 0.05)
    alpha[hot] = 3.0
    return rng.dirichlet(alpha, size=n)


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    v = 400
    return {"harm": synth(120, v, list(range(30)), rng), "ben": synth(120, v, list(range(200, 230)), rng),
            "harm_test": synth(80, v, list(range(30)), rng), "ben_test": synth(80, v, list(range(200, 230)), rng)}


def decode(v):
    return "!!" if v % 50 == 7 else f"tok{v}"   # a few punctuation-only tokens


def test_separable_data_is_detected(data):
    b = lade.build(data["harm"], data["ben"], decode, {0}, k=60)
    assert lade.flag(b, data["harm_test"]).mean() > 0.8
    assert lade.flag(b, data["ben_test"]).mean() < 0.05
    assert lade.score(b, data["harm_test"]).mean() < lade.score(b, data["ben_test"]).mean()


def test_token_selection_skips_special_and_punctuation(data):
    toks = lade.select_tokens(data["harm"].mean(0), data["ben"].mean(0), decode, {0, 1}, k=100)
    assert len(toks) == 100 == len(set(toks))
    assert not {0, 1} & set(toks) and not any(t % 50 == 7 for t in toks)


def test_features_are_l1_normalised_and_top_m_zero_fills(data):
    x = lade.featurize(data["harm"], [1, 2, 3, 4])
    assert np.allclose(x.sum(1), 1.0)
    cut = lade.keep_top_m(data["harm"], 20)
    assert ((cut > 0).sum(1) <= 20).all() and np.allclose(cut.max(1), data["harm"].max(1))
    assert np.array_equal(cut[cut > 0], data["harm"][cut > 0])


def test_top_m_versions_run_and_mostly_agree(data):
    full = lade.build(data["harm"], data["ben"], decode, {0}, k=60)
    top = lade.build(data["harm"], data["ben"], decode, {0}, k=60, top_m=20)
    api = lade.build(data["harm"], data["ben"], decode, {0}, k=60, top_m=20, select_from_top_m=True)
    q = np.concatenate([data["harm_test"], data["ben_test"]])
    assert (lade.flag(full, q) == lade.flag(top, q)).mean() > 0.9
    assert (lade.flag(full, q) == lade.flag(api, q)).mean() > 0.9


def test_matches_authors_code(data):
    """Same tokens, threshold and decisions as third_party/LADE (skipped if it or scikit-learn is absent)."""
    pytest.importorskip("sklearn")
    src = REPO / "third_party" / "LADE"
    if not (src / "lade" / "detector.py").exists():
        pytest.skip("third_party/LADE not cloned")
    import importlib.util

    spec = importlib.util.spec_from_file_location("lade_ref_detector", src / "lade" / "detector.py")
    ref = importlib.util.module_from_spec(spec)
    sys.modules["lade_ref_detector"] = ref
    spec.loader.exec_module(ref)
    b = lade.build(data["harm"], data["ben"], decode, {0}, k=60)
    w = np.ones(60)
    their = ref.KNNDetector(ref.featurize(data["harm"][:, b["tokens"]], w), 0.9, 5, 200, 42)
    assert their.tau == pytest.approx(b["detector"].tau, rel=1e-9)
    q = np.concatenate([data["harm_test"], data["ben_test"]])
    assert np.allclose(their.distance(ref.featurize(q[:, b["tokens"]], w)), lade.score(b, q), atol=1e-9)
    assert np.array_equal(their(ref.featurize(q[:, b["tokens"]], w)), lade.flag(b, q))
