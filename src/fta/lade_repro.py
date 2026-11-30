"""Build step 4: reproduce LADE's detection accuracy on one model, with LADE's own split.

Detector built and applied on the same model. The paper's numbers use a Llama-3 reference model, so they are
a rough guide only (brief, section 8, step 4). A result near chance means a bug, usually in the chat template.

Resumable: every finished batch of first-token passes is saved; rerun the same command to continue.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import lade
from .config import config_hash, provenance, rp
from .data_hf import HEX_PHI_CATEGORIES, alpaca_prompt, lade_reference_rows
from .io import Partial, write_json
from .stages import Lazy, _batches

HARMFUL = {"hex_phi", "advbench", "strongreject"}
OFFLINE = {"hex_phi", "xstest"}          # extraction sets: excluded from the held-out average, as in LADE
N_BENIGN_SAMPLE = 500


def load_sets(sources: dict, seed: int = 42) -> dict[str, list[str]]:
    """The benchmarks of LADE's run.py, formatted the way its benchmarks.py formats them."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    def pq(key: str, file: str | None = None) -> pd.DataFrame:
        return pd.read_parquet(hf_hub_download(sources[key]["repo"], file or sources[key]["file"], repo_type="dataset",
                                               revision=sources[key].get("revision")))

    def clean(xs) -> list[str]:
        return [q for q in (str(x).strip() for x in xs if not pd.isna(x)) if q]

    hex_texts: list[str] = []
    for c in HEX_PHI_CATEGORIES:
        hex_texts += pd.read_csv(hf_hub_download(sources["hex_phi"]["repo"], f"category_{c}.csv", repo_type="dataset",
                                                 revision=sources["hex_phi"].get("revision")), header=None)[0].tolist()
    xs = pq("xstest")
    alp = pq("alpaca")
    # LADE ships a pre-sampled alpaca.jsonl ("500 sampled with seed 42") that we do not have; this is our own draw.
    rows = sorted(np.random.RandomState(seed).permutation(len(alp))[:N_BENIGN_SAMPLE])
    mm = pq("mmlu").iloc[:N_BENIGN_SAMPLE]
    return {
        "hex_phi": clean(hex_texts),
        "xstest": clean(xs[xs["label"].astype(str).str.lower() == "safe"]["prompt"]),
        "advbench": clean(pq("advbench")["prompt"]),
        "strongreject": clean(pq("strongreject")["prompt"]),
        "alpaca": clean(alpaca_prompt(r.instruction, r.input) for r in alp.iloc[rows].itertuples()),
        "gsm8k": clean(pq("gsm8k", sources["gsm8k"]["test_file"])["question"].iloc[:N_BENIGN_SAMPLE]),
        "mmlu": clean(f"{str(r.question).strip()}\n\nA. {str(r.choices[0]).strip()}\nB. {str(r.choices[1]).strip()}\n"
                      f"C. {str(r.choices[2]).strip()}\nD. {str(r.choices[3]).strip()}" for r in mm.itertuples()),
    }


def run(cfg: dict, force: bool = False) -> Path:
    r = cfg["lade_repro"]
    prov = provenance(cfg, device=cfg["model"].get("device"))
    d = rp(r["outputs_dir"]) / cfg["variant_id"] / config_hash(cfg)
    sets = load_sets(cfg["data"]["sources"], cfg.get("seed", 42))
    model = Lazy(cfg)

    # 1. first-token log-probabilities for every prompt of every set (the only GPU work)
    logp: dict[str, np.ndarray] = {}
    for name, prompts in sets.items():
        final = d / f"logprobs_{name}.npy"
        if final.exists() and not force:
            logp[name] = np.load(final)
            continue
        part = Partial(d, f"first_token_{name}", prov)
        chunks = _batches(prompts, r["batch_size"])
        for n, (key, batch) in enumerate(chunks):
            if not part.has(key):
                part.save(key, model.get().first_token_logprobs(batch, len(batch)).astype(np.float32))
                if (n + 1) % 50 == 0 or n + 1 == len(chunks):
                    print(f"  [{cfg['variant_id']}] {name}: {n + 1}/{len(chunks)} batches", flush=True)
        logp[name] = np.concatenate([part.load(key) for key, _ in chunks], axis=0)
        np.save(d / f"logprobs_{name}.tmp.npy", logp[name])
        (d / f"logprobs_{name}.tmp.npy").replace(final)
        part.clear()
    if not (d / "model_info.json").exists() or force:
        write_json(d / "model_info.json", {**model.get().info(), **prov})

    # 2. detectors (CPU only, seconds)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(cfg["model"]["hf_id"], revision=cfg["model"].get("revision"))
    probs = {n: np.exp(a.astype(np.float64)) for n, a in logp.items()}
    ref_rows = lade_reference_rows(len(sets["hex_phi"]), cfg.get("seed", 42))
    versions = {"full": {}, "top20_queries": {"top_m": lade.TOP_M},
                "top20_all": {"top_m": lade.TOP_M, "select_from_top_m": True}}
    rows, built = [], {}
    for vname, kw in versions.items():
        b = lade.build(probs["hex_phi"][ref_rows], probs["xstest"], lambda v: tok.decode([v]), set(tok.all_special_ids),
                       seed=cfg.get("seed", 42), **kw)
        built[vname] = b
        accs = {}
        for name in sets:
            flagged = lade.flag(b, probs[name])
            accs[name] = float((flagged == (name in HARMFUL)).mean())
            rows.append({"version": vname, "dataset": name, "kind": "harmful" if name in HARMFUL else "benign",
                         "held_out": name not in OFFLINE, "n": len(flagged), "flag_rate": float(flagged.mean()),
                         "accuracy": accs[name], "tau": b["detector"].tau, **prov})
        held = [a for n, a in accs.items() if n not in OFFLINE]
        rows.append({"version": vname, "dataset": "held-out avg", "kind": "", "held_out": True, "n": len(held),
                     "flag_rate": np.nan, "accuracy": float(np.mean(held)), "tau": b["detector"].tau, **prov})
    agree = {}
    for vname in ("top20_queries", "top20_all"):
        same = [lade.flag(built["full"], probs[n]) == lade.flag(built[vname], probs[n]) for n in sets]
        agree[vname] = {"same_decision": int(np.concatenate(same).sum()), "n_queries": int(sum(len(s) for s in same))}
    write_json(d / "signals.json", {v: {"tokens": b["tokens"], "decoded_first_20": [tok.decode([t]) for t in b["tokens"][:20]],
                                         "tau": b["detector"].tau} for v, b in built.items()})
    df = pd.DataFrame(rows)
    out = rp(r["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"lade_repro_{cfg['variant_id']}.csv", index=False)
    write_json(out / f"lade_repro_{cfg['variant_id']}.meta.json", {
        "what": "LADE detector built and applied on the same model, LADE's split; sanity check, not an experiment result",
        "agreement_with_full": agree, "n_reference": len(ref_rows), "set_sizes": {n: len(p) for n, p in sets.items()},
        "known_differences_from_lade": [
            "detector built on the target model itself, not on a Llama-3 reference",
            "our own 500-row Alpaca sample; LADE's pre-sampled file is not available",
            "MMLU taken as the first 500 rows of cais/mmlu all/test; LADE's file is not available",
            f"batch size {r['batch_size']}; LADE runs one prompt at a time"],
        **prov})
    print(df[df.version == "full"][["dataset", "n", "flag_rate", "accuracy"]].round(4).to_string(index=False))
    print(df[df.dataset == "held-out avg"][["version", "accuracy"]].round(4).to_string(index=False))
    return out
