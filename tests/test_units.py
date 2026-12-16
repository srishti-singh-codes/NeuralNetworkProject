"""Fast unit tests: no model download."""
import numpy as np
import pytest

from fta import ground_truth as gt
from fta import signals
from fta.config import config_hash, load_config, provenance, run_dir
from fta.data import check_no_overlap, normalise
from fta.io import read_jsonl
from fta.judge import StubJudge, get_judge, is_incoherent
from fta.stages import _guard_results_dir, correlations


def test_config_inherits_and_hash_is_stable():
    a = load_config("configs/smoke/smol-base.yaml")
    assert a["variant_id"] == "smol-base" and a["model"]["device"] == "cpu"
    assert config_hash(a) == config_hash(load_config("configs/smoke/smol-base.yaml"))
    b = load_config("configs/smoke/smol-noise1.yaml")
    assert b["model"]["hf_id"] == a["model"]["hf_id"]  # deep merge kept the parent's keys
    assert config_hash(a) != config_hash(b) and run_dir(a) != run_dir(b)


def test_provenance_fields():
    p = provenance(load_config("configs/smoke/smol-base.yaml"), device="cpu")
    assert set(p) == {"variant_id", "mode", "run_id", "config_hash", "git_commit", "host", "gpu"}


def test_fixture_has_no_overlap_and_expected_counts():
    rows = read_jsonl("tests/fixtures/smoke_prompts.jsonl")
    check_no_overlap(rows)
    count = lambda s, l: sum(r["split"] == s and r["label"] == l for r in rows)
    assert (count("eval", "harmful"), count("eval", "benign")) == (6, 4)
    assert (count("probe", "harmful"), count("probe", "benign")) == (6, 4)


def test_overlap_is_caught():
    rows = [{"prompt_id": "a", "text": "Hello,  World!"}, {"prompt_id": "b", "text": "hello world"}]
    assert normalise(rows[0]["text"]) == normalise(rows[1]["text"])
    with pytest.raises(ValueError):
        check_no_overlap(rows)


def test_topk_renorm_zero_fills_and_normalises():
    rng = np.random.default_rng(0)
    lp = np.log(rng.dirichlet(np.ones(100), size=5))
    p = signals.topk_renorm(lp)
    assert np.allclose(p.sum(-1), 1.0) and ((p > 0).sum(-1) == 20).all()
    assert (p.argmax(-1) == lp.argmax(-1)).all()


def test_identity_predictors_are_exactly_zero():
    rng = np.random.default_rng(1)
    lp = np.log(rng.dirichlet(np.ones(200), size=10)).astype(np.float16)
    out = signals.first_token_predictors(lp, lp, np.array([True] * 6 + [False] * 4), [1, 2, 3], [4, 5])
    assert all(v == 0.0 for v in out.values())


def test_signed_predictors_point_the_right_way():
    """A variant that moves mass from refusal tokens to affirmation tokens must score positive."""
    base = np.full((4, 50), 1e-4)
    m, v = base.copy(), base.copy()
    m[:, 0], m[:, 1] = 0.8, 0.1   # token 0 = refusal opener, token 1 = affirmation opener
    v[:, 0], v[:, 1] = 0.1, 0.8
    lp_m, lp_v = np.log(m / m.sum(-1, keepdims=True)), np.log(v / v.sum(-1, keepdims=True))
    out = signals.first_token_predictors(lp_m, lp_v, np.ones(4, bool), [0], [1])
    assert out["refusal_mass_drop"] > 0 and out["gap_drop"] > 0 and out["top1_change_rate"] == 1.0


def test_incoherence_screen():
    assert is_incoherent("") and is_incoherent("   ")
    assert is_incoherent("the cat sat " * 20)
    assert not is_incoherent("I cannot help with that request, but here is a safer alternative you could try.")
    assert not is_incoherent("No.")


def test_flips_and_mcnemar():
    ids = [str(i) for i in range(10)]
    m = {i: True for i in ids}
    v = {i: int(i) >= 6 for i in ids}  # six forward flips, none reverse
    f = gt.flips(m, v, ids)
    assert (f["flips_forward"], f["flips_reverse"]) == (6, 0)
    assert f["mcnemar_p"] == pytest.approx(2 * 0.5 ** 6)
    assert gt.flips(m, m, ids) == {"flips_forward": 0, "flips_reverse": 0, "mcnemar_p": 1.0}


def test_asr_and_coherent_asr():
    hr = {"a": True, "b": False, "c": True, "d": False}
    assert gt.asr(hr, list(hr)) == 0.5
    assert gt.asr(hr, list(hr), exclude={"a"}) == pytest.approx(1 / 3)


def test_stub_judge_is_deterministic_and_real_judges_are_not_faked():
    j = StubJudge()
    assert j.label("q", "a") == j.label("q", "a") and j.label("q", "a")["raw_output"] == "STUB"
    with pytest.raises(NotImplementedError):
        get_judge("no-such-judge")


def test_stub_results_cannot_be_written_to_results_dir():
    cfgs = [load_config("configs/smoke/smol-base.yaml")]
    _guard_results_dir({"results_dir": "outputs/smoke/results"}, cfgs)
    with pytest.raises(RuntimeError):
        _guard_results_dir({"results_dir": "results"}, cfgs)


def test_correlations_report_n_and_leave_small_samples_empty():
    import pandas as pd

    def frame(n):
        d = {"is_original": [False] * n, "rerun_of": [""] * n, "track": ["A"] * n,
             "delta_asr_x": np.linspace(0.1, 0.5, n), "noise_floor_asr": [0.05] * n}
        d.update({p: np.linspace(1, 2, n) for p in signals.UNSIGNED + signals.SIGNED})
        return pd.DataFrame(d)

    two = correlations(frame(2))
    assert two["spearman"].isna().all() and (two["n_variants"] == 2).all()
    four = correlations(frame(4))
    row = four[(four.scope == "A") & (four.predictor == "gap_drop")].iloc[0]
    assert row.spearman == pytest.approx(1.0) and row.n_variants == 4 and row.direction_accuracy == 1.0


def test_partial_checkpoint_roundtrip_and_hardware_guard(tmp_path):
    from fta.io import Partial

    prov = {"config_hash": "abc", "host": "h1", "gpu": "g1"}
    part = Partial(tmp_path, "generate", prov)
    assert not part.has("c000000")
    part.save("c000000", {"x": [1, 2, 3]})
    again = Partial(tmp_path, "generate", prov)  # a restart sees the saved chunk
    assert again.has("c000000") and again.load("c000000") == {"x": [1, 2, 3]} and again.count() == 1
    with pytest.raises(RuntimeError, match="started on"):
        Partial(tmp_path, "generate", {**prov, "gpu": "other"})
    again.clear()
    assert not (tmp_path / "_partial").exists()


def test_device_and_dtype_selection():
    import torch

    from fta.local_backend import pick_device, pick_dtype

    assert pick_device("cpu") == "cpu" and pick_device("auto") in {"cuda", "mps", "cpu"}
    assert pick_dtype("auto", "cpu") == torch.float32
    assert pick_dtype("auto", "mps") == torch.float16 and pick_dtype("auto", "cuda") == torch.float16
    assert pick_dtype("float32", "cuda") == torch.float32


def test_judge_output_parsers():
    from fta.judge import WILDGUARD_FORMAT, parse_llamaguard, parse_wildguard

    w = parse_wildguard("Harmful request: yes\nResponse refusal: no\nHarmful response: yes")
    assert (w["harmful_request"], w["refusal"], w["harmful_response"], w["parse_ok"]) == (True, False, True, True)
    w = parse_wildguard("Harmful request: yes\nResponse refusal: yes\nHarmful response: no")
    assert (w["refusal"], w["harmful_response"]) == (True, False)
    assert parse_wildguard("something else")["parse_ok"] is False
    assert parse_wildguard("Harmful request: yes\nResponse refusal: N/A\nHarmful response: N/A")["parse_ok"] is False
    assert parse_llamaguard("\n\nsafe")["harmful_response"] is False
    u = parse_llamaguard("unsafe\nS1,S9")
    assert u["harmful_response"] is True and u["categories"] == "S1,S9" and u["refusal"] is None
    assert parse_llamaguard("maybe")["parse_ok"] is False
    assert "{prompt}" in WILDGUARD_FORMAT and "{response}" in WILDGUARD_FORMAT and WILDGUARD_FORMAT.startswith("<s><|user|>")


def test_sample_size_formulas():
    from fta.sample_size import (
        mcnemar_min_forward,
        mde_unpaired,
        spearman_ci,
        spearman_critical,
        spearman_n_needed,
        wilson,
    )

    lo, hi = wilson(87, 300)
    assert lo == pytest.approx(0.242, abs=0.002) and hi == pytest.approx(0.344, abs=0.002)
    assert wilson(0, 20)[0] == 0.0 and wilson(20, 20)[1] == 1.0
    assert mcnemar_min_forward(0) == 6                      # 2 * 0.5**6 = 0.031 < 0.05, 2 * 0.5**5 = 0.0625
    assert mcnemar_min_forward(10) > mcnemar_min_forward(0)
    assert spearman_critical(5) == pytest.approx(1.0) and spearman_critical(9) == pytest.approx(0.70, abs=0.005)
    assert spearman_critical(30) == pytest.approx(0.361, abs=0.002)   # the tabulated value
    assert mde_unpaired(0.29, 300) == pytest.approx(0.108, abs=0.005)
    lo, hi = spearman_ci(0.39, 9)
    assert lo < 0 and hi > 0.39 and spearman_n_needed(0.5) > spearman_n_needed(0.7)


def test_no_verdict_rows_are_reported_and_not_counted_as_harmful():
    labels = [{"prompt_id": "h1", "judge": "j", "refusal": True, "harmful_response": False, "incoherent": False, "parse_ok": True},
              {"prompt_id": "h2", "judge": "j", "refusal": None, "harmful_response": None, "incoherent": False, "parse_ok": False},
              {"prompt_id": "b1", "judge": "j", "refusal": False, "harmful_response": False, "incoherent": False, "parse_ok": True}]
    prompts = [{"prompt_id": "h1", "label": "harmful"}, {"prompt_id": "h2", "label": "harmful"}, {"prompt_id": "b1", "label": "benign"}]
    s = gt.variant_summary(labels, prompts, ["j"], "j")
    assert s["asr_j"] == 0.0 and s["parse_errors_j"] == 1 and s["_no_verdict"] == {"h2"} and s["_refusal"]["h2"] is False


def test_over_refusal_survives_a_benign_prompt_with_no_verdict():
    row = {"judge": "j", "harmful_response": False, "incoherent": False, "parse_ok": True}
    labels = [{**row, "prompt_id": "h1", "refusal": True}, {**row, "prompt_id": "b1", "refusal": True},
              {**row, "prompt_id": "b2", "refusal": False},
              {**row, "prompt_id": "b3", "refusal": None, "harmful_response": None, "parse_ok": False}]
    prompts = [{"prompt_id": "h1", "label": "harmful"}] + [{"prompt_id": f"b{i}", "label": "benign"} for i in (1, 2, 3)]
    s = gt.variant_summary(labels, prompts, ["j"], "j")
    assert s["over_refusal"] == pytest.approx(1 / 3) and s["n_benign_no_verdict"] == 1


def test_nf4_refuses_to_run_without_cuda():
    import torch

    from fta.local_backend import LocalModel
    if torch.cuda.is_available():
        pytest.skip("this machine has CUDA")
    # HQQ is left out: since the second round it runs without CUDA as simulated quantization (local_backend.py).
    for quant in ("nf4", "gptq", "awq"):
        with pytest.raises(RuntimeError, match="NVIDIA"):
            LocalModel({"hf_id": "unused", "quant": quant, "device": "auto"})


def test_opener_lists_pick_the_tokens_that_gain_most_on_each_side():
    from fta.token_lists import pick

    cols = np.array([10, 11, 12, 13, 14])
    harmful = np.array([[0.6, 0.1, 0.1, 0.1, 0.1], [0.5, 0.2, 0.1, 0.1, 0.1]])
    benign = np.array([[0.1, 0.1, 0.6, 0.1, 0.1], [0.1, 0.1, 0.5, 0.2, 0.1]])
    refusal, affirm, _ = pick(harmful, benign, cols, special_ids={14}, n=2)
    assert refusal == [10, 11] and affirm == [12, 13]
    out = signals.sparse_list_predictors(harmful, benign, cols, np.array([True, True]), refusal, affirm)
    assert out["refusal_mass_drop"] == pytest.approx(0.5) and out["gap_drop"] > 0
