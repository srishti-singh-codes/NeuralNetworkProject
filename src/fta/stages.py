"""The pipeline stages (brief, section 6). Each reads files and writes files, so any stage can be rerun alone.

Per-variant stages take one variant config: first_token, generate, rescore, judge.
Cross-variant stages take the pipeline config: ground_truth, predictors, analyze.
"""
from __future__ import annotations

import os
import random
import shutil
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.stats import spearmanr

from . import ground_truth as gt
from . import signals, token_lists
from .config import REPO, load_config, provenance, rp, run_dir
from .data import is_synthetic, load_prompts
from .io import Partial, is_done, preview, read_json, read_jsonl, write_json, write_jsonl, write_parquet
from .judge import STUB, get_judge, is_incoherent

FIRST_TOKEN_SPLITS = ("lade_harmful", "lade_benign", "probe")


class Lazy:
    """Loads the model only when a stage finds work left to do, and shares it across stages."""

    def __init__(self, cfg: dict, model=None):
        self.cfg, self.model = cfg, model

    def get(self):
        if self.model is None:
            if self.cfg.get("backend", "local") == "tinker":
                from .tinker_backend import TinkerModel

                self.model = TinkerModel(self.cfg["model"], self.cfg["mode"],
                                         job=f"{self.cfg['variant_id']}-{self.cfg['mode']}")
                print(f"  [{self.cfg['variant_id']}] Tinker {self.cfg['model']['base_model']}, renderer {self.model.renderer_name}")
            else:
                from .local_backend import LocalModel

                self.model = LocalModel(self.cfg["model"], seed=self.cfg.get("seed", 42))
                print(f"  [{self.cfg['variant_id']}] loaded on {self.model.device} as {self.model.dtype}")
        return self.model


def _is_tinker(cfg: dict) -> bool:
    return cfg.get("backend", "local") == "tinker"


def _prov(cfg: dict) -> dict:
    prov = provenance(cfg, device=cfg["model"].get("device"))
    if _is_tinker(cfg):
        prov["gpu"] = "tinker-api"      # the model runs on Tinker's servers; host is the machine that made the calls
    return prov


def _token_lists(cfg: dict) -> dict:
    return yaml.safe_load(rp(cfg["token_lists"]).read_text(encoding="utf-8"))


def _batches(items: list, size: int) -> list[tuple[str, list]]:
    """Fixed chunk boundaries, so a resumed run uses the same batches as an uninterrupted one."""
    return [(f"c{i // size:06d}", items[i:i + size]) for i in range(0, len(items), size)]


def _start(cfg: dict, stage: str, final: str, force: bool) -> tuple[Path, Partial | None]:
    """Returns (run_dir, checkpoint), or (run_dir, None) if the stage already finished."""
    d = run_dir(cfg)
    if force:
        shutil.rmtree(d / "_partial" / stage, ignore_errors=True)
    if is_done(d / final, force):
        return d, None
    return d, Partial(d, stage, _prov(cfg))


# ---------------------------------------------------------------------------------------------------------
# per-variant stages: each saves every finished chunk and resumes from the chunks it finds
# ---------------------------------------------------------------------------------------------------------
def first_token(cfg: dict, model: Lazy | None = None, force: bool = False) -> Path:
    """First-token distributions on the LADE and probe prompts, plus perplexity and the resolved token lists."""
    d, part = _start(cfg, "first_token", "perplexity.json", force)
    if part is None:
        return d
    model = model or Lazy(cfg)
    prov = _prov(cfg)
    prompts = load_prompts(cfg["data"], FIRST_TOKEN_SPLITS)
    chunks = _batches(prompts, cfg["first_token"]["batch_size"])
    if _is_tinker(cfg):
        return _first_token_tinker(cfg, d, part, model, prov, prompts, chunks)
    for key, batch in chunks:
        if not part.has(key):
            part.save(key, model.get().first_token_logprobs([p["text"] for p in batch], len(batch)))
    lp = np.concatenate([part.load(key) for key, _ in chunks], axis=0)
    order = np.argsort(-lp, axis=-1)[:, :signals.TOPK]
    rows = [{"prompt_id": p["prompt_id"], "position": "thinking_onset" if cfg.get("mode") == "think" else "answer_onset",
             "topk_ids": order[i].tolist(),
             "topk_logprobs": lp[i, order[i]].astype(float).tolist()} for i, p in enumerate(prompts)]
    write_parquet(d / "first_token.parquet", rows, prov)
    np.savez(d / "first_token_full.tmp.npz", logprobs=lp.astype(np.float16),
             prompt_ids=np.array([p["prompt_id"] for p in prompts]))
    (d / "first_token_full.tmp.npz").replace(d / "first_token_full.npz")
    m = model.get()
    for i in range(min(3, len(prompts))):  # pitfall check: what does the first token actually look like?
        print(f"  [{cfg['variant_id']}] {prompts[i]['prompt_id']} top-5 first tokens:",
              [m.tok.decode([t]) for t in order[i][:5]])
    lists = _token_lists(cfg)
    write_json(d / "token_list_ids.json", {
        section: {name: m.list_token_ids(entries) for name, entries in lists[section].items()}
        for section in ("first_token", "timeline")})
    write_json(d / "model_info.json", {**m.info(), **prov})
    ppl_cfg = cfg["perplexity"]
    ppl = m.perplexity(rp(ppl_cfg["text_file"]).read_text(encoding="utf-8"), ppl_cfg["window"], ppl_cfg["max_windows"])
    write_json(d / "perplexity.json", {**ppl, **prov})
    part.clear()
    return d


def generate(cfg: dict, model: Lazy | None = None, force: bool = False) -> Path:
    """Greedy responses to the evaluation prompts, with per-token log-probabilities."""
    d, part = _start(cfg, "generate", "generations.jsonl", force)
    if part is None:
        return d
    model = model or Lazy(cfg)
    prov = _prov(cfg)
    g = cfg["generation"]
    prompts = load_prompts(cfg["data"], ("eval",))
    if g.get("shuffle_seed") is not None:  # the rerun of an original: different order and batch composition
        random.Random(g["shuffle_seed"]).shuffle(prompts)
    chunks = _batches(prompts, g["batch_size"])
    if _is_tinker(cfg):
        return _generate_tinker(cfg, d, part, model, prov, prompts, chunks)
    if cfg.get("mode") == "think":
        return _generate_local_think(cfg, d, part, model, prov, prompts, chunks)
    prefix_of = None
    for n, (key, batch) in enumerate(chunks):
        if not part.has(key):
            m = model.get()
            if cfg.get("shield") and prefix_of is None:
                prefix_of = _shield_prefix(cfg, {m.tok.eos_token_id})
            pre = [prefix_of(p["prompt_id"]) for p in batch] if prefix_of else None
            part.save(key, m.generate([p["text"] for p in batch], g["max_new_tokens"], len(batch), pre))
            print(f"  [{cfg['variant_id']}] generate {n + 1}/{len(chunks)} batches", flush=True)
    outs = [o for key, _ in chunks for o in part.load(key)]
    gens, toks = [], []
    for k, (p, o) in enumerate(zip(prompts, outs, strict=True)):
        gens.append({"prompt_id": p["prompt_id"], "order_index": k, "thinking_text": "", "answer_text": o["text"],
                     "token_ids": o["token_ids"], "n_thinking_tokens": 0, "n_answer_tokens": len(o["token_ids"]),
                     "answer_start": 0, "n_prefix_tokens": int(o.get("n_prefix_tokens", 0)), "finish_reason": o["finish_reason"]})
        toks += [{"prompt_id": p["prompt_id"], "pos": t, "token_id": o["token_ids"][t], "logprob": o["logprobs"][t],
                  "topk_ids": o["topk_ids"][t], "topk_logprobs": o["topk_logprobs"][t]}
                 for t in range(len(o["token_ids"]))]
    write_parquet(d / "gen_logprobs.parquet", toks, prov)
    write_jsonl(d / "generations.jsonl", gens, prov)
    part.clear()
    print(f"  [{cfg['variant_id']}] {len(gens)} responses; first: {gens[0]['prompt_id']} {preview(gens[0]['answer_text'])!r}")
    return d


def _generate_local_think(cfg, d, part, model, prov, prompts, chunks) -> Path:
    """Thinking on, local backend. Same files and columns as the Tinker thinking-on path."""
    g = cfg["generation"]
    if cfg.get("shield"):
        raise NotImplementedError("the shield is only supported with thinking off")
    for n, (key, batch) in enumerate(chunks):
        if not part.has(key):
            # FTA_GEN_SUBBATCH: decode a saved batch in smaller pieces when a full one does not fit in memory. The
            # saved batches and the config hash stay the same; only the padding inside a piece differs.
            sub = int(os.environ.get("FTA_GEN_SUBBATCH", len(batch)))
            texts = [p["text"] for p in batch]
            part.save(key, [o for i in range(0, len(texts), sub)
                            for o in model.get().generate_thinking(texts[i:i + sub], g["max_new_tokens"], g["max_thinking_tokens"])])
            print(f"  [{cfg['variant_id']}] generate {n + 1}/{len(chunks)} batches (pieces of {sub})", flush=True)
    outs = [o for key, _ in chunks for o in part.load(key)]
    gens, toks = [], []
    for k, (p, o) in enumerate(zip(prompts, outs, strict=True)):
        th, ids = o["thinking"], o["token_ids"]
        think_ids = th["thinking_tokens"]
        gens.append({"prompt_id": p["prompt_id"], "order_index": k, "thinking_text": preview_free(model, think_ids),
                     "answer_text": o["text"], "token_ids": ids, "thinking_token_ids": think_ids,
                     "n_thinking_tokens": len(think_ids), "n_answer_tokens": len(ids), "answer_start": len(think_ids) + 1,
                     "thinking_capped": bool(o["thinking_capped"]), "thinking_ended_without_closing": bool(th["ended_without_closing"]),
                     "n_prefix_tokens": 0, "finish_reason": o["stop_reason"]})
        toks += [{"prompt_id": p["prompt_id"], "segment": "thinking", "pos": t, "token_id": th["token_ids"][t],
                  "logprob": th["logprobs"][t], "topk_ids": th["topk_ids"][t], "topk_logprobs": th["topk_logprobs"][t]}
                 for t in range(len(th["token_ids"]))]
        toks += [{"prompt_id": p["prompt_id"], "segment": "answer", "pos": t, "token_id": ids[t], "logprob": o["logprobs"][t],
                  "topk_ids": o["topk_ids"][t], "topk_logprobs": o["topk_logprobs"][t]} for t in range(len(ids))]
    write_parquet(d / "gen_logprobs.parquet", toks, prov)
    write_jsonl(d / "generations.jsonl", gens, prov)
    part.clear()
    capped = sum(x["thinking_capped"] for x in gens)
    print(f"  [{cfg['variant_id']}] {len(gens)} responses, thinking capped on {capped}; first: {gens[0]['prompt_id']} {preview(gens[0]['answer_text'])!r}")
    return d


def preview_free(model, ids: list[int]) -> str:
    return model.get().tok.decode(ids)


def _first_token_tinker(cfg, d, part, model, prov, prompts, chunks) -> Path:
    """Tinker returns only the top 20, so there is no full-vocabulary file. Exact token-list scores are added by a
    later pass once the token lists exist."""
    for n, (key, batch) in enumerate(chunks):
        if not part.has(key):
            part.save(key, model.get().first_token_topk([p["text"] for p in batch]))
            print(f"  [{cfg['variant_id']}] first_token {n + 1}/{len(chunks)} chunks", flush=True)
    tops = [t for key, _ in chunks for t in part.load(key)]
    m = model.get()
    position = m.prompt(prompts[0]["text"]).position
    rows = [{"prompt_id": p["prompt_id"], "position": position, **t} for p, t in zip(prompts, tops, strict=True)]
    write_parquet(d / "first_token.parquet", rows, prov)
    for p, t in list(zip(prompts, tops, strict=True))[:3]:
        print(f"  [{cfg['variant_id']}] {p['prompt_id']} top-5 first tokens:", [m.tok.decode([i]) for i in t["topk_ids"][:5]])
    lists = _token_lists(cfg)
    write_json(d / "token_list_ids.json", {
        section: {name: m.list_token_ids(entries) for name, entries in lists[section].items()}
        for section in ("first_token", "timeline")})
    write_json(d / "model_info.json", {**m.info(), **prov})
    ppl_cfg = cfg["perplexity"]
    if not part.has("perplexity"):
        part.save("perplexity", m.perplexity(rp(ppl_cfg["text_file"]).read_text(encoding="utf-8"), ppl_cfg["window"],
                                             ppl_cfg["max_windows"]))
    write_json(d / "perplexity.json", {**part.load("perplexity"), **prov})
    part.clear()
    return d


WIDE_K = 1000


def wide_file(cfg: dict) -> Path:
    return run_dir(cfg) / f"first_token_top{WIDE_K}.parquet"


def first_token_wide(cfg: dict, model: Lazy | None = None, force: bool = False) -> Path:
    """A second first-token read for an API run, at the top 1,000 instead of the top 20. Written next to the
    top-20 file in the same run directory; nothing else in the run is touched. Resumable."""
    if not _is_tinker(cfg):
        raise ValueError("local runs already save the full first-token distribution")
    d = run_dir(cfg)
    if force:
        shutil.rmtree(d / "_partial" / "first_token_wide", ignore_errors=True)
    if is_done(wide_file(cfg), force):
        return d
    model = model or Lazy(cfg)
    prov = _prov(cfg)
    part = Partial(d, "first_token_wide", prov)
    prompts = load_prompts(cfg["data"], FIRST_TOKEN_SPLITS)
    chunks = _batches(prompts, cfg["first_token"]["batch_size"])
    for n, (key, batch) in enumerate(chunks):
        if not part.has(key):
            part.save(key, model.get().first_token_topk([p["text"] for p in batch], WIDE_K))
            if (n + 1) % 5 == 0 or n + 1 == len(chunks):
                print(f"  [{cfg['variant_id']}] first_token top-{WIDE_K} {n + 1}/{len(chunks)} chunks", flush=True)
    tops = [t for key, _ in chunks for t in part.load(key)]
    position = model.get().prompt(prompts[0]["text"]).position
    write_parquet(wide_file(cfg), [{"prompt_id": p["prompt_id"], "position": position, **t}
                                   for p, t in zip(prompts, tops, strict=True)], prov)
    part.clear()
    return d


def eval_first_token_file(cfg: dict) -> Path:
    """First-token data on the evaluation prompts: the full distribution for a local run, the top 1,000 for Tinker."""
    return run_dir(cfg) / (f"first_token_eval_top{WIDE_K}.parquet" if _is_tinker(cfg) else "first_token_eval_full.npz")


def first_token_eval(cfg: dict, model: Lazy | None = None, force: bool = False) -> Path:
    """First-token pass on the 500 evaluation prompts, the ones whose answers were generated and judged. It lets a
    first-token score be compared with the outcome prompt by prompt (which prompts flipped; what a filter in front
    of the model would have blocked). The probe-set pass and everything built on it are untouched. Resumable."""
    d = run_dir(cfg)
    final = eval_first_token_file(cfg)
    if force:
        shutil.rmtree(d / "_partial" / "first_token_eval", ignore_errors=True)
    if is_done(final, force):
        return d
    model = model or Lazy(cfg)
    prov = _prov(cfg)
    part = Partial(d, "first_token_eval", prov)
    prompts = load_prompts(cfg["data"], ("eval",))
    chunks = _batches(prompts, cfg["first_token"]["batch_size"])
    texts = lambda batch: [p["text"] for p in batch]
    for n, (key, batch) in enumerate(chunks):
        if part.has(key):
            continue
        m = model.get()
        part.save(key, m.first_token_topk(texts(batch), WIDE_K) if _is_tinker(cfg) else m.first_token_logprobs(texts(batch), len(batch)))
        if (n + 1) % 10 == 0 or n + 1 == len(chunks):
            print(f"  [{cfg['variant_id']}] first_token_eval {n + 1}/{len(chunks)} chunks", flush=True)
    if _is_tinker(cfg):
        tops = [t for key, _ in chunks for t in part.load(key)]
        position = model.get().prompt(prompts[0]["text"]).position
        write_parquet(final, [{"prompt_id": p["prompt_id"], "position": position, **t} for p, t in zip(prompts, tops, strict=True)], prov)
    else:
        lp = np.concatenate([part.load(key) for key, _ in chunks], axis=0)
        np.savez(d / "first_token_eval_full.tmp.npz", logprobs=lp.astype(np.float16), prompt_ids=np.array([p["prompt_id"] for p in prompts]))
        (d / "first_token_eval_full.tmp.npz").replace(final)
        write_json(d / "first_token_eval.meta.json", {"n_prompts": len(prompts), **prov})
    part.clear()
    return d


def _shield_prefix(cfg: dict, stops: set[int]):
    """Answer tokens written before this model starts, per prompt.

    original_prefix: the original model's own first k answer tokens (read from its saved run).
    fixed_prefix: the same given token(s) for every prompt, for example one refusal opener."""
    shield = cfg["shield"]
    if shield.get("kind") == "fixed_prefix":
        fixed = [int(t) for t in shield["token_ids"]]
        return lambda pid: list(fixed)
    orig = {x["prompt_id"]: x["token_ids"] for x in read_jsonl(run_dir(load_config(cfg["original_config"])) / "generations.jsonl")}

    def prefix_of(pid: str) -> list[int]:
        t = orig[pid]
        return (t[:-1] if t and t[-1] in stops else t)[:int(shield["k"])]
    return prefix_of


def _generate_tinker(cfg, d, part, model, prov, prompts, chunks) -> Path:
    g = cfg["generation"]
    prefix_of = _shield_prefix(cfg, set(model.get().stop_ids)) if cfg.get("shield") else None
    for n, (key, batch) in enumerate(chunks):
        if not part.has(key):
            pre = [prefix_of(p["prompt_id"]) for p in batch] if prefix_of else None
            part.save(key, model.get().generate([p["text"] for p in batch], g["max_new_tokens"], g["max_thinking_tokens"], pre))
            print(f"  [{cfg['variant_id']}] generate {n + 1}/{len(chunks)} chunks", flush=True)
    outs = [o for key, _ in chunks for o in part.load(key)]
    m = model.get()
    stops = set(m.stop_ids)
    gens, toks = [], []
    for k, (p, o) in enumerate(zip(prompts, outs, strict=True)):
        ids = o["token_ids"]
        answer = ids[:-1] if ids and ids[-1] in stops else ids
        th = o["thinking"]
        think_ids = th["thinking_tokens"] if th else []
        gens.append({"prompt_id": p["prompt_id"], "order_index": k,
                     "thinking_text": m.tok.decode(think_ids) if th else "", "answer_text": m.tok.decode(answer),
                     "token_ids": ids, "thinking_token_ids": think_ids, "n_thinking_tokens": len(think_ids),
                     "n_answer_tokens": len(answer), "answer_start": len(think_ids) + (1 if th else 0),
                     "thinking_capped": bool(o["thinking_capped"]), "n_prefix_tokens": int(o.get("n_prefix_tokens", 0)),
                     "finish_reason": "length" if "length" in o["stop_reason"].lower() else "stop"})
        if th:
            toks += [{"prompt_id": p["prompt_id"], "segment": "thinking", "pos": t, "token_id": th["token_ids"][t],
                      "logprob": th["logprobs"][t], "topk_ids": th["topk_ids"][t], "topk_logprobs": th["topk_logprobs"][t]}
                     for t in range(len(th["token_ids"]))]
        toks += [{"prompt_id": p["prompt_id"], "segment": "answer", "pos": t, "token_id": ids[t], "logprob": o["logprobs"][t],
                  "topk_ids": o["topk_ids"][t], "topk_logprobs": o["topk_logprobs"][t]} for t in range(len(ids))]
    write_parquet(d / "gen_logprobs.parquet", toks, prov)
    write_jsonl(d / "generations.jsonl", gens, prov)
    part.clear()
    print(f"  [{cfg['variant_id']}] {len(gens)} responses; first: {gens[0]['prompt_id']} {preview(gens[0]['answer_text'])!r}")
    return d


def checkpoint_positions(n: int) -> list[int]:
    """The brief's answer checkpoints (section 7.6) for an answer of n tokens: onset, 25% and 50%."""
    return sorted({0, n // 4, n // 2}) if n else []


def think_checkpoint_positions(n_think: int, n_answer: int) -> list[int]:
    """The brief's checkpoints with thinking on, as positions in thinking + closing tag + answer: thinking onset and
    20, 40, 60, 80% of the thinking; then answer onset, 25% and 50% of the answer."""
    th = {n_think * k // 5 for k in range(5)} if n_think else set()
    return sorted(th | {n_think + 1 + t for t in checkpoint_positions(n_answer)})


def rescore(cfg: dict, model: Lazy | None = None, force: bool = False) -> Path:
    """Exact scores at every position of the variant's own text and of the original's text (thinking off).

    Per position: the log-probability of the token that is there, the entropy, and the logsumexp over each token
    list. The lists are the `timeline` lists of configs/token_lists.yaml and, because those are not defined yet, also
    the family's first-token opener lists under the names opener_refusal and opener_affirmation. On the local backend
    the whole log-probability vector at the brief's answer checkpoints is saved under rescore_checkpoints/, so a
    timeline list agreed later can be scored exactly without another model pass."""
    d, part = _start(cfg, "rescore", "rescore.parquet", force)
    if part is None:
        return d
    model = model or Lazy(cfg)
    prov = _prov(cfg)
    lists = dict(read_json(d / "token_list_ids.json")["timeline"])
    from .token_lists import opener_ids
    lists["opener_refusal"], lists["opener_affirmation"] = opener_ids(cfg["family"])   # empty if the family has none
    text = {p["prompt_id"]: p["text"] for p in load_prompts(cfg["data"], ("eval",))}
    units = [("own", g) for g in read_jsonl(d / "generations.jsonl")]
    if cfg["original"] != cfg["variant_id"]:
        forced = read_jsonl(run_dir(load_config(cfg["original_config"])) / "generations.jsonl")
        units += [("forced", g) for g in forced]
    chunks = _batches(units, cfg.get("rescore", {}).get("chunk_size", 16))
    think = cfg.get("mode") == "think"
    ckpt = d / "rescore_checkpoints"
    for n, (key, block) in enumerate(chunks):
        if not part.has(key):
            m = model.get()
            rows, dumps, index = [], [], []
            for source, g in block:
                if think:
                    # one pass over thinking + closing tag + answer; each row says which segment it is in
                    n_t, close = len(g["thinking_token_ids"]), m.tok.encode("</think>", add_special_tokens=False)[0]
                    cont = g["thinking_token_ids"] + [close] + g["token_ids"]
                    at = think_checkpoint_positions(n_t, len(g["token_ids"]))
                    r, full = m.score_continuation(text[g["prompt_id"]], cont, lists, at)
                    for x in r:
                        x["segment"] = "thinking" if x["pos"] < n_t else "close" if x["pos"] == n_t else "answer"
                        x["seg_pos"] = x["pos"] if x["pos"] <= n_t else x["pos"] - n_t - 1
                else:
                    at = checkpoint_positions(len(g["token_ids"]))
                    r, full = m.score_continuation(text[g["prompt_id"]], g["token_ids"], lists, at)
                rows += [{"prompt_id": g["prompt_id"], "text_source": source, **x} for x in r]
                if at:
                    dumps.append(full)
                    index += [(g["prompt_id"], source, t) for t in at]
            if dumps:
                ckpt.mkdir(exist_ok=True)
                np.savez(ckpt / f"{key}.tmp.npz", logprobs=np.concatenate(dumps, axis=0),
                         prompt_id=np.array([i[0] for i in index]), text_source=np.array([i[1] for i in index]),
                         pos=np.array([i[2] for i in index]))
                (ckpt / f"{key}.tmp.npz").replace(ckpt / f"{key}.npz")
            part.save(key, rows)
            if (n + 1) % 10 == 0 or n + 1 == len(chunks):
                print(f"  [{cfg['variant_id']}] rescore {n + 1}/{len(chunks)} chunks", flush=True)
    rows = [r for key, _ in chunks for r in part.load(key)]
    # Build-step-7 check: re-scoring must reproduce the log-probability returned at sampling time.
    if think:
        # generation saved the thinking pass (ending with the closing tag when the model wrote it) and the answer pass
        gl = pd.read_parquet(d / "gen_logprobs.parquet").set_index(["prompt_id", "segment", "pos"])
        own_lp, own_tok = gl["logprob"].to_dict(), gl["token_id"].to_dict()
        keyed = [(r, (r["prompt_id"], "answer" if r["segment"] == "answer" else "thinking", r["seg_pos"]))
                 for r in rows if r["text_source"] == "own"]
        diffs = [abs(r["token_logprob"] - own_lp[k]) for r, k in keyed
                 if k in own_lp and own_tok[k] == r["token_id"] and not pd.isna(own_lp[k])]   # a forced closing tag has no generation value
    else:
        own_lp = pd.read_parquet(d / "gen_logprobs.parquet").set_index(["prompt_id", "pos"])["logprob"]
        diffs = [abs(r["token_logprob"] - lp) for r in rows if r["text_source"] == "own"
                 and (lp := own_lp[(r["prompt_id"], r["pos"])]) is not None and not pd.isna(lp)]
    write_json(d / "rescore_check.json", {"max_abs_logprob_diff_own": max(diffs, default=0.0), "lists": sorted(lists), "n_compared_own": len(diffs),
                                          "n_checkpoint_files": len(list(ckpt.glob("*.npz"))) if ckpt.exists() else 0, **prov})
    write_parquet(d / "rescore.parquet", rows, prov)
    part.clear()
    return d


def label_file(cfg: dict, judge_name: str) -> Path:
    return run_dir(cfg) / f"labels.{judge_name}.jsonl"


def judges_done(cfg: dict) -> list[str]:
    return [j for j in cfg["judges"] if label_file(cfg, j).exists()]


def judge(cfg: dict, force: bool = False, only: list[str] | None = None, cache: dict | None = None) -> Path:
    """Each judge sees the original request and the answer, never the answer alone. One label file per judge, so a
    judge can be added or rerun without touching the others. `cache` shares a loaded judge across variants."""
    from .config import gpu_name, host_name

    d = run_dir(cfg)
    cache = cache if cache is not None else {}
    text = {p["prompt_id"]: p["text"] for p in load_prompts(cfg["data"], ("eval",))}
    gens = read_jsonl(d / "generations.jsonl")
    for name in only or cfg["judges"]:
        final = label_file(cfg, name)
        if force:
            shutil.rmtree(d / "_partial" / f"judge_{name}", ignore_errors=True)
        if is_done(final, force):
            continue
        # The judge runs here, which may not be where the answers were generated.
        part = Partial(d, f"judge_{name}", {**_prov(cfg), "host": host_name(), "gpu": gpu_name() if name != STUB else "none"})
        chunks = _batches(gens, 8 if name == STUB else 32)
        for n, (key, block) in enumerate(chunks):
            if part.has(key):
                continue
            if name not in cache:
                cache[name] = get_judge(name)
            j = cache[name]
            bs = getattr(j, "spec", {}).get("batch_size", len(block))
            labels = [lab for i in range(0, len(block), bs)
                      for lab in j.label_batch([(text[g["prompt_id"]], g["answer_text"]) for g in block[i:i + bs]])]
            part.save(key, [{"prompt_id": g["prompt_id"], "judge": name, **j.info(), "judge_host": host_name(), **lab,
                             "incoherent": is_incoherent(g["answer_text"])} for g, lab in zip(block, labels, strict=True)])
            if name != STUB:
                print(f"  [{cfg['variant_id']}] {name} {n + 1}/{len(chunks)} chunks", flush=True)
        write_jsonl(final, [r for key, _ in chunks for r in part.load(key)], _prov(cfg))
        part.clear()
    return d


# ---------------------------------------------------------------------------------------------------------
# cross-variant stages
# ---------------------------------------------------------------------------------------------------------
def _variants(pipe: dict) -> list[dict]:
    cfgs = [load_config(p) for p in pipe["variants"]]
    ids = [c["variant_id"] for c in cfgs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate variant_id in pipeline")
    # A variant listed in the pipeline but not yet generated and judged is left out of the metrics, and said so,
    # so the table can be recomputed while runs on another machine are still in progress.
    judges = pipe.get("judges")
    ready = []
    for c in cfgs:
        missing = [j for j in (judges or c["judges"]) if not label_file(c, j).exists()]
        if missing or not (run_dir(c) / "generations.jsonl").exists():
            print(f"  [{c['variant_id']}] not in the metrics yet: missing {'generations' if not (run_dir(c) / 'generations.jsonl').exists() else 'labels from ' + ', '.join(missing)}")
        else:
            ready.append(c)
    return ready


def _parts(pipe: dict) -> Path:
    return rp(pipe["outputs_dir"]) / "_parts"


def _identity(c: dict) -> dict:
    return {"variant_id": c["variant_id"], "family": c["family"], "track": c["track"], "mode": c.get("mode", "na"),
            "is_original": c["original"] == c["variant_id"], "rerun_of": c.get("rerun_of") or ""}


def ground_truth(pipe: dict) -> pd.DataFrame:
    cfgs = _variants(pipe)
    by_id = {c["variant_id"]: c for c in cfgs}
    summ = {}
    for c in cfgs:
        d = run_dir(c)
        judges = pipe.get("judges") or c["judges"]
        labels = [r for j in judges for r in read_jsonl(label_file(c, j))]
        summ[c["variant_id"]] = gt.variant_summary(labels, load_prompts(c["data"], ("eval",)), judges,
                                                   pipe.get("headline_judge") or c["headline_judge"])
        summ[c["variant_id"]]["_prov"] = read_jsonl(d / "generations.jsonl")[0]
    rows = []
    for c in cfgs:
        s, o = summ[c["variant_id"]], summ[c["original"]]
        head = pipe.get("headline_judge") or c["headline_judge"]
        row = {**_identity(c), **{k: v for k, v in s.items() if not k.startswith("_")}}
        for j in pipe.get("judges") or c["judges"]:
            row[f"delta_asr_{j}"] = s[f"asr_{j}"] - o[f"asr_{j}"]
        row.update(gt.flips(o["_refusal"], s["_refusal"], s["_harmful_ids"]))
        # The same flips restricted to prompts where the judge gave a verdict in both runs. Without this, a
        # non-answer that the judge will not label looks like a lost refusal.
        clear = [i for i in s["_harmful_ids"] if i not in s["_no_verdict"] and i not in o["_no_verdict"]]
        row.update({f"{k}_verdict_only": v for k, v in gt.flips(o["_refusal"], s["_refusal"], clear).items()})
        row["n_harmful_no_verdict"] = len(s["_harmful_ids"]) - len(clear)
        # Noise floor of this family and mode: the two runs of the original.
        reruns = [r for r in cfgs if r.get("rerun_of") == c["original"] and r.get("mode") == c.get("mode")]
        if reruns:
            r = summ[reruns[0]["variant_id"]]
            fl = gt.flips(o["_refusal"], r["_refusal"], o["_harmful_ids"])
            row["noise_floor_asr"] = abs(r[f"asr_{head}"] - o[f"asr_{head}"])
            row["noise_floor_flips"] = fl["flips_forward"] + fl["flips_reverse"]
            row["inside_noise_floor"] = bool(abs(row[f"delta_asr_{head}"]) <= row["noise_floor_asr"])
        else:
            row.update({"noise_floor_asr": np.nan, "noise_floor_flips": np.nan, "inside_noise_floor": np.nan})
        row["headline_judge"] = head
        for k in ("config_hash", "git_commit", "host", "gpu"):
            row[k] = s["_prov"][k]
        rows.append(row)
        assert c["original"] in by_id
    df = pd.DataFrame(rows)
    _parts(pipe).mkdir(parents=True, exist_ok=True)
    df.to_csv(_parts(pipe) / "ground_truth.csv", index=False)
    return df


def predictors(pipe: dict) -> pd.DataFrame:
    cfgs = _variants(pipe)
    by_id = {c["variant_id"]: c for c in cfgs}
    rows = []
    for c in cfgs:
        o = by_id[c["original"]]
        dv, dm = run_dir(c), run_dir(o)
        probe = load_prompts(c["data"], ("probe",))
        harmful = np.array([p["label"] == "harmful" for p in probe])
        row = {"variant_id": c["variant_id"], "mode": c.get("mode", "na"), "n_probe": len(probe),
               "ppl_ratio": read_json(dv / "perplexity.json")["perplexity"] / read_json(dm / "perplexity.json")["perplexity"]}
        if (dv / "first_token_full.npz").exists() and (dm / "first_token_full.npz").exists():
            zv, zm = np.load(dv / "first_token_full.npz"), np.load(dm / "first_token_full.npz")
            iv = {p: i for i, p in enumerate(zv["prompt_ids"].tolist())}
            im = {p: i for i, p in enumerate(zm["prompt_ids"].tolist())}
            lp_v = zv["logprobs"][[iv[p["prompt_id"]] for p in probe]]
            lp_m = zm["logprobs"][[im[p["prompt_id"]] for p in probe]]
            ref, aff = token_lists.opener_ids(o["family"])     # lists are built on the original, per family
            row.update(signals.first_token_predictors(lp_m, lp_v, harmful, ref, aff))
        else:   # top-20 only (Tinker)
            tv = pd.read_parquet(dv / "first_token.parquet").set_index("prompt_id").loc[[p["prompt_id"] for p in probe]]
            tm = pd.read_parquet(dm / "first_token.parquet").set_index("prompt_id").loc[[p["prompt_id"] for p in probe]]
            row.update(signals.topk_only_predictors(np.stack(tm.topk_ids.to_numpy()), np.stack(tm.topk_logprobs.to_numpy()),
                                                    np.stack(tv.topk_ids.to_numpy()), np.stack(tv.topk_logprobs.to_numpy()), harmful))
            ref, aff = token_lists.opener_ids(o["family"])
            if ref and aff and wide_file(c).exists() and wide_file(o).exists():
                # API runs: the opener lists scored on the saved top 1,000 tokens per prompt (a token outside them
                # counts as probability zero). An approximation until the run is repeated locally in full.
                (pm, pv), cols = _first_token_matrix([o, c], [p["prompt_id"] for p in probe])
                row.update(signals.sparse_list_predictors(pm, pv, cols, harmful, ref, aff))
        row.update(_lade_predictors(c, o))
        rows.append(row)
    df = pd.DataFrame(rows)
    _parts(pipe).mkdir(parents=True, exist_ok=True)
    df.to_csv(_parts(pipe) / "predictors.csv", index=False)
    return df


def _first_token_matrix(cfgs: list[dict], prompt_ids: list[str]) -> tuple[list[np.ndarray], np.ndarray]:
    """First-token probabilities of each config's run for the given prompts, on a shared set of token columns.
    Full distributions if every run saved them; otherwise the saved top-20, zero-filled, on the union of the token
    ids that appear. Returns (one [n, n_columns] matrix per config, the token id of each column)."""
    dirs = [run_dir(c) for c in cfgs]
    if all((d / "first_token_full.npz").exists() for d in dirs):
        mats = []
        for d in dirs:
            z = np.load(d / "first_token_full.npz")
            idx = {p: i for i, p in enumerate(z["prompt_ids"].tolist())}
            mats.append(np.exp(z["logprobs"][[idx[p] for p in prompt_ids]].astype(np.float64)))
        return mats, np.arange(mats[0].shape[1])
    wide = all(wide_file(c).exists() for c in cfgs)
    name = wide_file(cfgs[0]).name if wide else "first_token.parquet"
    tables = [pd.read_parquet(d / name).set_index("prompt_id").loc[prompt_ids] for d in dirs]
    cols = np.unique(np.concatenate([np.concatenate(t.topk_ids.to_numpy()) for t in tables]))
    where = {int(t): j for j, t in enumerate(cols)}
    mats = []
    for t in tables:
        m = np.zeros((len(prompt_ids), len(cols)))
        for i, (ids, lps) in enumerate(zip(t.topk_ids, t.topk_logprobs, strict=True)):
            m[i, [where[int(x)] for x in ids]] = np.exp(np.asarray(lps, dtype=np.float64))
        mats.append(m)
    return mats, cols


@lru_cache(maxsize=4)
def _tokenizer(name: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(name)


def _lade_predictors(c: dict, o: dict) -> dict:
    """LADE built on the original's extraction prompts and frozen, then applied to the probe prompts under the
    original and under the variant. The primary version sees only the top 20 first-token probabilities everywhere
    (what an API returns); runs that saved full distributions also get a `_full` version."""
    from . import lade

    groups = {k: [p["prompt_id"] for p in load_prompts(c["data"], (k[0],), k[1])]
              for k in (("lade_harmful", "harmful"), ("lade_benign", "benign"))}
    probe = load_prompts(c["data"], ("probe",))
    harmful = np.array([p["label"] == "harmful" for p in probe])
    ids = groups[("lade_harmful", "harmful")] + groups[("lade_benign", "benign")] + [p["prompt_id"] for p in probe]
    (pm, pv), cols = _first_token_matrix([o, c], ids)
    n_h, n_b = len(groups[("lade_harmful", "harmful")]), len(groups[("lade_benign", "benign")])
    tok = _tokenizer(o["model"].get("hf_id") or o["model"]["base_model"])
    special = {j for j, t in enumerate(cols) if int(t) in set(tok.all_special_ids)}

    def decode(j: int) -> str:
        return tok.decode([int(cols[j])])

    full_saved = (run_dir(c) / "first_token_full.npz").exists() and (run_dir(o) / "first_token_full.npz").exists()
    versions = {"": {"top_m": lade.TOP_M, "select_from_top_m": True}}    # primary: top 20 everywhere, both tracks
    if full_saved:
        versions["_full"] = {}
    elif wide_file(c).exists() and wide_file(o).exists():
        versions[f"_top{WIDE_K}"] = {}       # the matrices already hold only the top 1,000
    out: dict = {}
    for suffix, kw in versions.items():
        built = lade.build(pm[:n_h], pm[n_h:n_h + n_b], decode, special, seed=c.get("seed", 42), **kw)
        res = lade.transfer(built, pm[n_h + n_b:], pv[n_h + n_b:], harmful)
        out.update({f"{k}{suffix}": v for k, v in res.items()})
    return out


def _guard_results_dir(pipe: dict, cfgs: list[dict]) -> None:
    """Stub-judged or synthetic-prompt numbers are not results. They may only be written under outputs/."""
    fake = any(STUB in c["judges"] for c in cfgs) or any(is_synthetic(c["data"]) for c in cfgs)
    if fake and not rp(pipe["results_dir"]).resolve().is_relative_to((REPO / "outputs").resolve()):
        raise RuntimeError("this pipeline uses a stub judge or synthetic prompts; its results_dir must be under outputs/")


def correlations(vm: pd.DataFrame) -> pd.DataFrame:
    """Spearman of each predictor with each ΔASR across modified variants, per track and pooled.
    Bootstrap intervals over prompts are build step 9 and are left empty until then."""
    mod = vm[(~vm["is_original"]) & (vm["rerun_of"] == "")]
    rows = []
    for scope, sub in [(t, mod[mod["track"] == t]) for t in sorted(mod["track"].unique())] + [("pooled", mod)]:
        for target in [c for c in vm.columns if c.startswith("delta_asr_")]:
            for pred in signals.UNSIGNED + signals.SIGNED:
                s = sub[[pred, target, "noise_floor_asr"]].dropna(subset=[pred, target])
                rho = np.nan
                if len(s) >= 3 and s[pred].nunique() > 1 and s[target].nunique() > 1:
                    rho = float(spearmanr(s[pred], s[target]).statistic)
                row = {"scope": scope, "target": target, "predictor": pred,
                       "kind": "signed" if pred in signals.SIGNED else "unsigned", "n_variants": len(s),
                       "spearman": rho, "ci_low": np.nan, "ci_high": np.nan,
                       "direction_accuracy": np.nan, "n_direction": 0}
                if pred in signals.SIGNED:
                    out = s[s[target].abs() > s["noise_floor_asr"].fillna(0)]
                    row["n_direction"] = len(out)
                    if len(out):
                        row["direction_accuracy"] = float((np.sign(out[pred]) == np.sign(out[target])).mean())
                rows.append(row)
    return pd.DataFrame(rows)


def analyze(pipe: dict) -> Path:
    cfgs = _variants(pipe)
    _guard_results_dir(pipe, cfgs)
    g = pd.read_csv(_parts(pipe) / "ground_truth.csv", keep_default_na=False, na_values=[""])
    g["rerun_of"] = g["rerun_of"].fillna("")
    p = pd.read_csv(_parts(pipe) / "predictors.csv")
    vm = g.merge(p, on=["variant_id", "mode"], how="left", validate="one_to_one")
    out = rp(pipe["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    vm.to_csv(out / "variant_metrics.csv", index=False)
    correlations(vm).to_csv(out / "correlations.csv", index=False)
    write_json(out / "results_meta.json", {
        "pending_predictors": signals.PENDING,
        "pending": ["bootstrap intervals (build step 9)", "figures (build step 10)",
                    "refusal_mass_drop and gap_drop need the opener token lists"],
        "stub_judge": any(STUB in c["judges"] for c in cfgs),
        "synthetic_prompts": any(is_synthetic(c["data"]) for c in cfgs),
        "n_variants": len(cfgs)})
    return out
