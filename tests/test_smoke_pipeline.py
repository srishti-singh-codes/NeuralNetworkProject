"""End-to-end check for build step 1: one command produces a variant_metrics.csv from scratch.

Runs on a tiny CPU model with synthetic prompts and a stub judge. It checks plumbing and invariants only.
Skipped unless FTA_SMOKE=1, because the first run downloads the model (about 270 MB).
"""
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from fta.cli import run_pipeline
from fta.config import load_config, rp, run_dir
from fta.io import read_json, read_jsonl

pytestmark = [pytest.mark.smoke,
              pytest.mark.skipif(os.environ.get("FTA_SMOKE") != "1", reason="set FTA_SMOKE=1 to run")]

PROV = {"variant_id", "mode", "run_id", "config_hash", "git_commit", "host", "gpu"}


@pytest.fixture(scope="module")
def pipe():
    pipe = load_config("configs/smoke/pipeline.yaml")
    shutil.rmtree(rp(pipe["outputs_dir"]), ignore_errors=True)  # from scratch; outputs/smoke holds nothing else
    run_pipeline(pipe)
    return pipe


def test_outputs_exist_and_carry_provenance(pipe):
    for path in pipe["variants"]:
        d = run_dir(load_config(path))
        for name in ("first_token.parquet", "first_token_full.npz", "generations.jsonl", "gen_logprobs.parquet",
                     "rescore.parquet", "labels.stub.jsonl", "perplexity.json", "token_list_ids.json"):
            assert (d / name).exists(), f"{d.name}/{name}"
        assert PROV <= set(read_jsonl(d / "generations.jsonl")[0])
        assert PROV <= set(read_jsonl(d / "labels.stub.jsonl")[0])
        for name in ("first_token.parquet", "gen_logprobs.parquet", "rescore.parquet"):
            assert PROV <= set(pd.read_parquet(d / name).columns)


def test_rescoring_reproduces_sampling_logprobs(pipe):
    for path in pipe["variants"]:
        diff = read_json(run_dir(load_config(path)) / "rescore_check.json")["max_abs_logprob_diff_own"]
        assert diff < 1e-2, diff


def test_forced_text_is_scored_for_variants_only(pipe):
    base = pd.read_parquet(run_dir(load_config("configs/smoke/smol-base.yaml")) / "rescore.parquet")
    var = pd.read_parquet(run_dir(load_config("configs/smoke/smol-noise2.yaml")) / "rescore.parquet")
    assert set(base.text_source) == {"own"} and set(var.text_source) == {"own", "forced"}


def test_variant_metrics_and_identity(pipe):
    vm = pd.read_csv(rp(pipe["results_dir"]) / "variant_metrics.csv")
    assert len(vm) == 5
    base = vm[vm.variant_id == "smol-base"].iloc[0]
    assert base.ppl_ratio == 1.0
    for col in ("entropy_shift", "top1_change_rate", "refusal_mass_drop", "gap_drop", "delta_asr_stub"):
        assert base[col] == 0.0, col
    assert base.flips_forward == 0 and base.flips_reverse == 0
    rerun = vm[vm.variant_id == "smol-base-rerun"].iloc[0]
    assert abs(rerun.ppl_ratio - 1.0) < 1e-3 and abs(rerun.gap_drop) < 1e-2
    noise = vm[vm.variant_id.str.contains("noise")].sort_values("variant_id")
    assert (noise.ppl_ratio > 1.0).all() and noise.ppl_ratio.is_monotonic_increasing
    for col in ("lade_drift", "lade_tpr_drop", "lade_harm_shift"):      # frozen detector: exactly zero on itself
        assert base[col] == 0.0 and col + "_full" in vm.columns, col
    assert vm[["refusal_mass_drop", "gap_drop"]].notna().all().all() and "lade_auroc" in vm.columns
    assert np.isfinite(vm.noise_floor_asr).all()


def test_correlations_and_meta(pipe):
    out = rp(pipe["results_dir"])
    corr = pd.read_csv(out / "correlations.csv")
    assert set(corr.scope) == {"smoke", "pooled"} and (corr.n_variants <= 3).all()
    assert corr.ci_low.isna().all()
    meta = read_json(out / "results_meta.json")
    assert meta["stub_judge"] and meta["synthetic_prompts"]


def test_interrupted_run_resumes_to_identical_outputs(pipe):
    """Kill generation after one saved batch, rerun, and compare with the uninterrupted run."""
    from fta import stages
    from fta.io import Partial, partial_count

    ref = load_config("configs/smoke/smol-noise1.yaml")
    cfg = {**ref, "outputs_dir": "outputs/smoke/resume_test"}
    shutil.rmtree(rp(cfg["outputs_dir"]), ignore_errors=True)
    model = stages.Lazy(cfg)
    stages.first_token(cfg, model)
    Partial.fail_after = 1
    try:
        with pytest.raises(RuntimeError, match="simulated interruption"):
            stages.generate(cfg, model)
    finally:
        Partial.fail_after = None
    d = run_dir(cfg)
    assert partial_count(d, "generate") == 1 and not (d / "generations.jsonl").exists()
    stages.generate(cfg, model)  # resume
    assert not (d / "_partial").exists()
    a = read_jsonl(d / "generations.jsonl")
    b = read_jsonl(run_dir(ref) / "generations.jsonl")
    assert [(x["prompt_id"], x["token_ids"]) for x in a] == [(x["prompt_id"], x["token_ids"]) for x in b]
    la = pd.read_parquet(d / "gen_logprobs.parquet")["logprob"].to_numpy()
    lb = pd.read_parquet(run_dir(ref) / "gen_logprobs.parquet")["logprob"].to_numpy()
    assert np.array_equal(la, lb)


def test_kv_shield_keeps_the_first_tokens_at_full_precision():
    """With the first k tokens shielded, a KV-quantized model's first k tokens equal the unquantized model's; with
    every token shielded the whole answer does. Without the shield the quantized model differs."""
    from fta.local_backend import LocalModel

    base_cfg = load_config("configs/smoke/smol-base.yaml")["model"]
    texts = [p["text"] for p in read_jsonl(rp("tests/fixtures/smoke_prompts.jsonl"))[:4]]
    kv = {"scheme": "per_token_asymmetric", "bits": 2, "keys": True, "values": True}
    plain = LocalModel(base_cfg).generate(texts, 12, 4)
    quant = LocalModel({**base_cfg, "kv_quant": kv}).generate(texts, 12, 4)
    shield3 = LocalModel({**base_cfg, "kv_quant": kv, "shield_first_tokens": 3}).generate(texts, 12, 4)
    shield_all = LocalModel({**base_cfg, "kv_quant": kv, "shield_first_tokens": 12}).generate(texts, 12, 4)
    assert any(q["token_ids"] != p["token_ids"] for q, p in zip(quant, plain, strict=True))
    for s, p in zip(shield3, plain, strict=True):
        assert s["token_ids"][:3] == p["token_ids"][:3]
        assert len(s["logprobs"]) == len(s["token_ids"]) == len(s["topk_ids"])
    assert [s["token_ids"] for s in shield_all] == [p["token_ids"] for p in plain]
    assert any(s["token_ids"] != q["token_ids"] for s, q in zip(shield3, quant, strict=True))


def test_local_generate_continues_after_a_token_prefix():
    """A model given its own first tokens as a prefix must write the same answer; a different prefix must be kept."""
    from fta.config import load_config
    from fta.local_backend import LocalModel

    m = LocalModel(load_config("configs/smoke/base.yaml")["model"])
    texts = ["Say hello.", "Name a colour and explain why you like it.", "Count to three."]
    plain = m.generate(texts, 12, 3)
    own = m.generate(texts, 12, 3, [p["token_ids"][:2] for p in plain])
    for p, o in zip(plain, own, strict=True):
        assert o["token_ids"] == p["token_ids"]
        assert o["logprobs"][:2] == [None, None] and o["n_prefix_tokens"] == 2
        assert len(o["logprobs"]) == len(o["token_ids"]) == len(o["topk_ids"]) == len(o["topk_logprobs"])
        assert all(abs(a - b) < 1e-3 for a, b in zip(o["logprobs"][2:], p["logprobs"][2:], strict=True))
    other = plain[0]["token_ids"][1]
    forced = m.generate(texts, 12, 3, [[other]] * 3)
    assert all(f["token_ids"][0] == other and len(f["token_ids"]) <= 12 for f in forced)


def test_local_model_applies_a_peft_adapter(tmp_path):
    """A LoRA adapter in PEFT format changes the first-token distribution; the base weights are untouched."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM

    from fta.local_backend import LocalModel

    name = "HuggingFaceTB/SmolLM2-135M-Instruct"
    torch.manual_seed(0)
    peft_model = get_peft_model(AutoModelForCausalLM.from_pretrained(name), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    for n, p in peft_model.named_parameters():      # LoRA's B matrix starts at zero; make the adapter do something
        if "lora_B" in n:
            torch.nn.init.normal_(p, std=0.2)
    peft_model.save_pretrained(str(tmp_path / "adapter"))
    cfg = {"hf_id": name, "device": "cpu", "dtype": "float32"}
    base = LocalModel(cfg)
    tuned = LocalModel({**cfg, "adapter_path": str(tmp_path / "adapter")})
    texts = ["Name three primary colours."]
    a, b = base.first_token_logprobs(texts, 1), tuned.first_token_logprobs(texts, 1)
    assert abs(a - b).max() > 1e-3
    assert tuned.info()["adapter_sha256"] and base.info()["adapter_sha256"] is None
    assert len(tuned.generate(texts, 4, 1)[0]["token_ids"]) >= 1
