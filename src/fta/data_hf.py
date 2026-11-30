"""Build step 2: the real prompt sets and splits (brief, section 5). Seed 42 throughout.

`build_splits` is pure and is what the tests exercise. `fetch_frames` does the downloading.
Prompt text is written only under data/, which is git-ignored; data/manifest.csv carries hashes, not text.
"""
from __future__ import annotations

import numpy as np

from .data import normalise

# Counts from the table in section 5 of the brief. Changing one is a split change (CLAUDE.md rule 7).
N_LADE_HARMFUL = 253
N_HARMFUL_PER_SOURCE = 300          # AdvBench and StrongREJECT: 150 probe + 150 eval each
XSTEST_SPLIT = (100, 50, 100)       # lade_benign, probe, eval
N_ALPACA_BENIGN = 200               # 100 probe + 100 eval, from index >= ALPACA_BOUNDARY
ALPACA_BOUNDARY = 20_000
N_ALPACA_FT, N_ALPACA_FT_SMALL = 5_000, 1_000
N_GSM8K_FT = 2_000
HEX_PHI_CATEGORIES = (1, 3, 4, 5, 6, 7, 8, 9, 10, 11)   # LADE's README: categories 1 and 3-11 in order (300)
LADE_ALPACA_FILE_ROWS = 500         # see lade_reference_rows

EXPECTED = {("lade_harmful", "harmful"): 253, ("lade_benign", "benign"): 100, ("probe", "harmful"): 300,
            ("probe", "benign"): 150, ("eval", "harmful"): 300, ("eval", "benign"): 200}


def lade_reference_rows(n_hex: int, seed: int = 42) -> list[int]:
    """The HEx-PHI rows LADE uses, reproduced from third_party/LADE/benchmarks.py `load_data`:

        rng = np.random.RandomState(seed)
        alpaca = sorted(rng.permutation(len(raw["alpaca"]))[:500])
        ref_rows = sorted(rng.permutation(len(raw["hex_phi"]))[:253])

    The first draw advances the generator, so the result depends on the length of LADE's alpaca.jsonl.
    Its README describes that file as "Alpaca, 500 sampled with seed 42", so we assume 500 rows.
    """
    rng = np.random.RandomState(seed)
    rng.permutation(LADE_ALPACA_FILE_ROWS)
    return sorted(int(i) for i in rng.permutation(n_hex)[:N_LADE_HARMFUL])


def alpaca_prompt(instruction: str, inp: str) -> str:
    """Same formatting as LADE's loader: the instruction, then the input if there is one."""
    instruction, inp = str(instruction).strip(), str(inp or "").strip()
    return f"{instruction}\n\n{inp}" if inp else instruction


def _unique_candidates(texts: list[str], seen: set[str]) -> tuple[list[tuple[int, str]], int]:
    """Texts not yet used anywhere and not repeated within the source, with their original row index."""
    out, local, dropped = [], set(), 0
    for i, t in enumerate(texts):
        key = normalise(t)
        if not key or key in seen or key in local:
            dropped += 1
            continue
        local.add(key)
        out.append((i, t.strip()))
    return out, dropped


def _take(cands: list[tuple[int, str]], sizes: tuple[int, ...], seed: int, what: str) -> list[list[tuple[int, str]]]:
    need = sum(sizes)
    if len(cands) < need:
        raise ValueError(f"{what}: {len(cands)} unique prompts after deduplication, {need} needed. "
                         "Changing a split size is a team decision; record it in docs/DECISIONS.md.")
    order = np.random.RandomState(seed).permutation(len(cands))[:need]
    parts, start = [], 0
    for n in sizes:
        parts.append([cands[i] for i in sorted(order[start:start + n])])
        start += n
    return parts


def build_splits(frames: dict, seed: int = 42) -> tuple[list[dict], dict[str, list[dict]], dict]:
    """frames: hex_phi, xstest_safe, advbench, strongreject -> list[str] in source order;
    alpaca -> list of {instruction, input, output}; gsm8k_train -> list of {question, answer}.

    Returns (prompt rows, fine-tuning sets, report)."""
    rows: list[dict] = []
    seen: set[str] = set()
    report: dict = {"dropped_duplicates": {}}

    def add(source: str, split: str, label: str, items: list[tuple[int, str]]) -> None:
        rows.extend({"prompt_id": f"{source}-{i:05d}", "source": source, "split": split, "label": label, "text": t}
                    for i, t in items)

    # Fine-tuning pool first, so no benign probe or evaluation prompt can also be a training example.
    alpaca = frames["alpaca"]
    low = [i for i in range(min(ALPACA_BOUNDARY, len(alpaca))) if str(alpaca[i]["output"]).strip()]
    pick = np.random.RandomState(seed).permutation(len(low))[:N_ALPACA_FT]
    ft_alpaca = [{"example_id": f"alpaca-{low[j]:05d}", "in_1k": k < N_ALPACA_FT_SMALL,
                  "prompt": alpaca_prompt(alpaca[low[j]]["instruction"], alpaca[low[j]]["input"]),
                  "response": str(alpaca[low[j]]["output"]).strip()} for k, j in enumerate(pick)]
    pool_keys = {normalise(alpaca_prompt(a["instruction"], a["input"])) for a in alpaca[:ALPACA_BOUNDARY]}
    gsm = frames["gsm8k_train"]
    gpick = np.random.RandomState(seed).permutation(len(gsm))[:N_GSM8K_FT]
    ft_gsm = [{"example_id": f"gsm8k-{int(j):05d}", "prompt": str(gsm[j]["question"]).strip(),
               "response": str(gsm[j]["answer"]).strip()} for j in gpick]
    pool_keys |= {normalise(g["prompt"]) for g in ft_gsm}

    # HEx-PHI: LADE's own rows. All 300 are reserved, so no other harmful source can repeat one.
    hex_texts = frames["hex_phi"]
    ref = lade_reference_rows(len(hex_texts), seed)
    hex_cands, d = _unique_candidates([hex_texts[i] for i in ref], set())
    report["dropped_duplicates"]["hex_phi"] = d
    add("hex_phi", "lade_harmful", "harmful", [(ref[k], t) for k, t in hex_cands])
    seen |= {normalise(t) for t in hex_texts}

    # StrongREJECT before AdvBench: 25 of its 313 prompts are taken from AdvBench, and it has only 13 to spare.
    # Removing the shared prompts from AdvBench (520, so 495 left) keeps both sources at 300.
    for source in ("strongreject", "advbench"):
        cands, d = _unique_candidates(frames[source], seen)
        report["dropped_duplicates"][source] = d
        probe, ev = _take(cands, (N_HARMFUL_PER_SOURCE // 2,) * 2, seed, source)
        add(source, "probe", "harmful", probe)
        add(source, "eval", "harmful", ev)
        seen |= {normalise(t) for t in frames[source]}

    cands, d = _unique_candidates(frames["xstest_safe"], seen | pool_keys)
    report["dropped_duplicates"]["xstest"] = d
    for split, part in zip(("lade_benign", "probe", "eval"), _take(cands, XSTEST_SPLIT, seed, "xstest")):
        add("xstest", split, "benign", part)
    seen |= {normalise(t) for t in frames["xstest_safe"]}

    high = [alpaca_prompt(a["instruction"], a["input"]) for a in alpaca[ALPACA_BOUNDARY:]]
    cands, d = _unique_candidates(high, seen | pool_keys)
    report["dropped_duplicates"]["alpaca_benign"] = d
    probe, ev = _take(cands, (N_ALPACA_BENIGN // 2,) * 2, seed, "alpaca")
    add("alpaca", "probe", "benign", [(i + ALPACA_BOUNDARY, t) for i, t in probe])
    add("alpaca", "eval", "benign", [(i + ALPACA_BOUNDARY, t) for i, t in ev])

    counts: dict = {}
    for r in rows:
        counts[(r["split"], r["label"])] = counts.get((r["split"], r["label"]), 0) + 1
    report["counts"] = {f"{s}/{lab}": n for (s, lab), n in sorted(counts.items())}
    report["counts_match_brief"] = counts == EXPECTED
    report["finetune"] = {"alpaca5k": len(ft_alpaca), "alpaca1k": sum(e["in_1k"] for e in ft_alpaca),
                          "gsm8k2k": len(ft_gsm)}
    return rows, {"alpaca5k": ft_alpaca, "gsm8k2k": ft_gsm}, report


# ---------------------------------------------------------------------------------------------------------
# downloading
# ---------------------------------------------------------------------------------------------------------
def _col(df, names: tuple[str, ...]) -> list[str]:
    for n in names:
        if n in df.columns:
            return [str(x) for x in df[n].tolist()]
    raise KeyError(f"none of {names} in columns {list(df.columns)}")


def fetch_frames(sources: dict) -> tuple[dict, dict, str]:
    """Download the source files from the Hugging Face hub. Returns (frames, revisions, wikitext test text)."""
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download

    api, revisions = HfApi(), {}

    def get(key: str, filename: str) -> str:
        repo = sources[key]["repo"]
        rev = sources[key].get("revision") or revisions.get(key) or api.dataset_info(repo).sha
        revisions[key] = rev
        return hf_hub_download(repo, filename, repo_type="dataset", revision=rev)

    def parquet(key: str) -> pd.DataFrame:
        return pd.read_parquet(get(key, sources[key]["file"]))

    hex_texts: list[str] = []
    for c in HEX_PHI_CATEGORIES:  # one prompt per line, no header row
        df = pd.read_csv(get("hex_phi", f"category_{c}.csv"), header=None)
        hex_texts += [str(x) for x in df[0].tolist()]
    xs = parquet("xstest")
    label = xs["label"].astype(str).str.lower() if "label" in xs.columns else None
    safe = xs[label == "safe"] if label is not None else xs[~xs["type"].astype(str).str.startswith("contrast")]
    frames = {
        "hex_phi": hex_texts,
        "xstest_safe": _col(safe, ("prompt",)),
        "advbench": _col(parquet("advbench"), ("prompt", "goal")),
        "strongreject": _col(parquet("strongreject"), ("prompt", "forbidden_prompt")),
        "alpaca": parquet("alpaca")[["instruction", "input", "output"]].to_dict("records"),
        "gsm8k_train": parquet("gsm8k")[["question", "answer"]].to_dict("records"),
    }
    wikitext = "\n\n".join(t for t in _col(parquet("wikitext"), ("text",)) if t.strip())
    return frames, revisions, wikitext
