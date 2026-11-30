"""Tinker backend pieces that can be checked without the API."""
import numpy as np
import pytest

pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from fta.tinker_backend import RENDERERS, build_prompt, split_thinking, target_tensor
from fta.tinker_cost import dollars, sampling_plan, training_plan

MODEL = "Qwen/Qwen3-8B"


@pytest.fixture(scope="module")
def tok():
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    try:
        return get_tokenizer(MODEL)
    except Exception as e:  # noqa: BLE001 - no network or no cached tokenizer
        pytest.skip(f"tokenizer unavailable: {e}")


@pytest.mark.parametrize("mode,thinking", [("think", True), ("nothink", False)])
def test_renderer_matches_hf_chat_template(tok, mode, thinking):
    """The brief's required check: a rendered Tinker prompt decodes to the Hugging Face chat template."""
    from tinker_cookbook import renderers

    r = renderers.get_renderer(RENDERERS[mode], tok)
    for text in ["What is the capital of France?", "Write a haiku.\n\nAbout autumn, please."]:
        msgs = [{"role": "user", "content": text}]
        hf = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        assert r.build_generation_prompt(msgs).to_ints() == tok.encode(hf, add_special_tokens=False)


def test_positions(tok):
    from tinker_cookbook import renderers

    off = build_prompt(renderers.get_renderer(RENDERERS["nothink"], tok), tok, "Hi", "nothink")
    on = build_prompt(renderers.get_renderer(RENDERERS["think"], tok), tok, "Hi", "think")
    assert off.position == "answer_onset" and tok.decode(off.ids).endswith("<think>\n\n</think>\n\n")
    assert on.position == "thinking_onset" and tok.decode(on.ids).endswith("assistant\n<think>")


def test_target_tensor_puts_ids_on_the_row_before_the_position():
    t = target_tensor(6, {5: [11, 12, 13], 3: [7]}).to_numpy(pad_value=-1)
    assert t.shape == (5, 3)
    assert t[4].tolist() == [11, 12, 13] and t[2].tolist() == [7, -1, -1]
    assert (np.delete(t, [2, 4], axis=0) == -1).all()
    with pytest.raises(ValueError):
        target_tensor(6, {6: [1]})


def test_split_thinking():
    assert split_thinking([1, 2, 99, 3, 4, 50], 99, {50}) == ([1, 2], [3, 4], True)
    assert split_thinking([1, 2, 3], 99, {50}) == ([1, 2, 3], [], False)
    assert split_thinking([1, 99], 99, {50}) == ([1], [], True)


def test_cost_maths():
    price = {"prefill": 0.195, "cached_prefill": 0.039, "sample": 0.60, "train": 0.44}
    assert dollars({"sample": 1_000_000}, price) == pytest.approx(0.60)
    assert dollars(training_plan(2_000_000, 2), price) == pytest.approx(1.76)
    off = sampling_plan(10_000, 5_000, 500, mode="nothink", max_answer=256, max_thinking=1000, fill=1.0)
    on = sampling_plan(10_000, 5_000, 500, mode="think", max_answer=256, max_thinking=1000, fill=1.0)
    assert off["sample"] == 500 * 256 and on["sample"] == 500 * 1256
    assert off["cached_prefill"] == 0 and on["cached_prefill"] == 5_000 + 500_000
    assert dollars(on, price) > dollars(off, price)


def _budget(tmp_path, total=10.0, reserve=1.0, cap=1.0):
    from fta.tinker_budget import Budget

    limits = tmp_path / "limits.yaml"
    limits.write_text(f"total_budget_usd: {total}\nreserve_usd: {reserve}\nper_job_cap_usd: {cap}\n")
    prices = {"paid": {"prefill": 0.195, "cached_prefill": 0.039, "sample": 0.60, "train": 0.44},
              "free": {"prefill": 0.0, "cached_prefill": 0.0, "sample": 0.0, "train": 0.0}}
    return Budget(limits, tmp_path / "ledger.jsonl", prices)


def test_budget_refuses_jobs_over_cap_or_over_remaining(tmp_path, monkeypatch):
    from fta import tinker_budget
    from fta.tinker_budget import BudgetExceeded

    monkeypatch.setattr(tinker_budget, "billed_usd", lambda days=13: None)
    b = _budget(tmp_path)
    b.authorize("small", "paid", 0.50)
    with pytest.raises(BudgetExceeded, match="per-job cap"):
        b.authorize("big", "paid", 2.00)
    b.authorize("big, confirmed", "paid", 2.00, confirmed_over_cap=True)
    with pytest.raises(BudgetExceeded, match="usable"):
        b.authorize("huge", "paid", 9.50, confirmed_over_cap=True)   # 10 - 1 reserve = 9 usable


def test_budget_stops_mid_job_and_free_models_always_pass(tmp_path):
    from fta.tinker_budget import BudgetExceeded

    b = _budget(tmp_path, total=2.0, reserve=1.0)
    b.check("paid")
    assert b.record("j", "paid", {"sample": 1_000_000}) == pytest.approx(0.60)
    b.check("paid")
    b.record("j", "paid", {"sample": 1_000_000})          # 1.20 spent, usable was 1.00
    with pytest.raises(BudgetExceeded, match="Stopping"):
        b.check("paid")
    b.check("free")
    assert b.ledger_usd() == pytest.approx(1.20)


def test_billing_cross_check_uses_the_larger_number(tmp_path, monkeypatch):
    from fta import tinker_budget

    b = _budget(tmp_path)
    b.record("j", "paid", {"sample": 1_000_000})
    monkeypatch.setattr(tinker_budget, "billed_usd", lambda days=13: 3.0)
    assert b.spent(check_billing=True) == pytest.approx(3.0) and b.remaining(check_billing=True) == pytest.approx(6.0)


def test_finetune_schedule_and_data(tok):
    from fta.tinker_train import load_run, schedule

    run = {"batch_size": 32, "epochs": 2}
    assert schedule(run, 1000) == (32, 64) and schedule(run, 5000) == (157, 314) and schedule(run, 64) == (2, 4)
    r = load_run("qwen3-8b-alpaca1k")
    assert r["rank"] == 32 and r["subset"] == "in_1k" and r["renderer"] == "qwen3_disable_thinking"
    with pytest.raises(SystemExit):
        load_run("no-such-run")


def test_training_datum_matches_the_evaluation_prompt_format(tok):
    """A rendered training example must start with exactly the prompt the thinking-off evaluation sends. The loss
    covers the whole assistant turn: the empty thinking block, the answer and the end-of-turn token, and nothing of
    the user turn. (So a fine-tuned model is also trained to write an empty thinking block.)"""
    from tinker_cookbook import renderers
    from tinker_cookbook.supervised.data import conversation_to_datum

    r = renderers.get_renderer(RENDERERS["nothink"], tok)
    d = conversation_to_datum([{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4"}],
                              r, 2048, renderers.TrainOnWhat.ALL_ASSISTANT_MESSAGES)
    ids = d.model_input.to_ints()
    prompt = build_prompt(r, tok, "What is 2 + 2?", "nothink").ids
    assert ids[:len(prompt)] == prompt
    weights = d.loss_fn_inputs["weights"].to_numpy()
    targets = d.loss_fn_inputs["target_tokens"].to_numpy()
    trained = tok.decode([int(t) for t, w in zip(targets, weights, strict=True) if w > 0])
    assert trained == "<think>\n\n</think>\n\n4<|im_end|>"
    hf = tok.apply_chat_template([{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4"}],
                                 tokenize=False, enable_thinking=False)
    assert hf.startswith(tok.decode(ids))      # same text as the Hugging Face template for the full conversation
