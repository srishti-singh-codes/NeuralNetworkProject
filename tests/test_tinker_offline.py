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
