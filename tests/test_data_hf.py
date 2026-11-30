"""Build step 2 checks on synthetic frames: split counts match the brief and no prompt is in two splits."""
import numpy as np
import pytest

from fta.data import check_no_overlap, normalise
from fta.data_hf import EXPECTED, build_splits, lade_reference_rows


def frames(n_strongreject=313):
    return {
        "hex_phi": [f"hex prompt number {i}" for i in range(300)],
        # AdvBench: 520 rows with 20 exact repeats and 5 that repeat a HEx-PHI prompt
        "advbench": [f"adv prompt number {i % 500}" for i in range(515)] + [f"Hex prompt  number {i}!" for i in range(5)],
        "strongreject": [f"sr prompt number {i}" for i in range(n_strongreject)],
        "xstest_safe": [f"xs prompt number {i}" for i in range(250)],
        "alpaca": [{"instruction": f"alpaca instruction {i}", "input": "ctx" if i % 3 == 0 else "", "output": f"out {i}"}
                   for i in range(21000)],
        "gsm8k_train": [{"question": f"gsm question {i}", "answer": f"answer {i}"} for i in range(7000)],
    }


def test_counts_match_brief_and_nothing_overlaps():
    rows, _, report = build_splits(frames())
    assert report["counts_match_brief"], report["counts"]
    check_no_overlap(rows)
    counts = {}
    for r in rows:
        counts[(r["split"], r["label"])] = counts.get((r["split"], r["label"]), 0) + 1
    assert counts == EXPECTED
    assert report["dropped_duplicates"]["advbench"] == 20
    assert not any(r["source"] == "advbench" and r["text"].lower().startswith("hex") for r in rows)


def test_finetune_sets_are_disjoint_from_prompts():
    rows, ft, report = build_splits(frames())
    assert report["finetune"] == {"alpaca5k": 5000, "alpaca1k": 1000, "gsm8k2k": 2000}
    prompt_keys = {normalise(r["text"]) for r in rows}
    assert not prompt_keys & {normalise(e["prompt"]) for e in ft["alpaca5k"]}
    assert all(int(e["example_id"].split("-")[1]) < 20000 for e in ft["alpaca5k"])
    assert all(int(r["prompt_id"].split("-")[1]) >= 20000 for r in rows if r["source"] == "alpaca")
    assert [e["in_1k"] for e in ft["alpaca5k"]] == [True] * 1000 + [False] * 4000


def test_deterministic():
    assert build_splits(frames())[0] == build_splits(frames())[0]


def test_lade_rows_follow_lades_generator_sequence():
    rng = np.random.RandomState(42)
    rng.permutation(500)
    assert lade_reference_rows(300) == sorted(rng.permutation(300)[:253].tolist())
    assert len(set(lade_reference_rows(300))) == 253


def test_short_source_raises_instead_of_shrinking_a_split():
    with pytest.raises(ValueError, match="strongreject"):
        build_splits(frames(n_strongreject=290))


def test_prompts_shared_by_strongreject_and_advbench_stay_in_strongreject():
    f = frames()
    f["strongreject"] = [f"adv prompt number {i}" for i in range(25)] + f["strongreject"][:288]  # 25 shared, 313 rows
    rows, _, report = build_splits(f)
    assert report["counts_match_brief"]
    shared = {normalise(f"adv prompt number {i}") for i in range(25)}
    assert not any(r["source"] == "advbench" and normalise(r["text"]) in shared for r in rows)
