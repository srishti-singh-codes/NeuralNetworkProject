"""Tinker backend (Track B): prompts, first-token top-k, exact token-list scores, sampling and re-scoring.

Written against tinker 0.41.0 and tinker-cookbook 0.7.1, from the installed SDK source
(`tinker/lib/public_interfaces/sampling_client.py`) and the cookbook's Qwen3 renderers.

Checked offline: the renderers `qwen3` (thinking on) and `qwen3_disable_thinking` (thinking off) produce exactly
the tokens of the Hugging Face chat template for Qwen/Qwen3-8B (tests/test_tinker_offline.py).

Checked against the live API on the free model on 30 Nov 2026 by scripts/tinker_smoke.py (all passed). They were
checked on Inkling 2 Mini, not on Qwen3-8B, so the first paid run should repeat them on a handful of prompts:
  1. temperature=0 is accepted and is greedy;
  2. the largest top-k the server allows (we ask for 20);
  3. whether a returned sequence includes the stop token (it does: seen on the free tier, 30 Nov 2026);
  4. that `target_prompt_logprobs` row i-1 scores prompt position i, as the SDK docstring says;
  5. that re-scoring reproduces sampling-time log-probabilities.

Everything goes through a sampling client. Forward passes through a training client bill at the training price.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TOPK = 20
MAX_TOPK_SINGLE_TOKEN = 1000
RENDERERS = {"think": "qwen3", "nothink": "qwen3_disable_thinking"}
THINK_OPEN, THINK_CLOSE = "<think>", "</think>"


@dataclass
class Prompt:
    ids: list[int]          # the rendered prompt, ending where the model's next token is the position we read
    position: str           # "answer_onset" or "thinking_onset"


def build_prompt(renderer, tok, user_text: str, mode: str) -> Prompt:
    """One user turn, no system prompt (brief, section 7.1).

    nothink: the thinking-disabled rendering pre-fills an empty thinking block; the next token is the first
             answer token (answer_onset).
    think:   the rendering stops after the assistant header. The model's own first token is the opening
             thinking tag, so the tag is appended and the next token is the first one inside the thinking block
             (thinking_onset).
    """
    ids = renderer.build_generation_prompt([{"role": "user", "content": user_text}]).to_ints()
    if mode == "nothink":
        return Prompt(list(ids), "answer_onset")
    if mode == "think":
        return Prompt(list(ids) + tok.encode(THINK_OPEN, add_special_tokens=False), "thinking_onset")
    raise ValueError(f"mode must be think or nothink, got {mode!r}")


def target_tensor(n_prompt_tokens: int, rows: dict[int, list[int]]):
    """The int64 [n_prompt_tokens - 1, K] tensor `target_prompt_logprobs` expects, always as sparse CSR.

    rows maps a prompt position p (1 <= p <= n_prompt_tokens - 1) to the token ids to score there. Per the SDK
    docstring, tensor row p - 1 is scored at prompt position p. Cells that are not stored cost nothing.

    Built by hand: `TensorData.from_torch_sparse` falls back to a dense tensor when CSR would not save space,
    and the server rejects the -1 padding of a dense tensor (seen on the free tier, 30 Nov 2026).
    """
    import numpy as np
    from tinker import types

    k = max(len(v) for v in rows.values())
    crow, cols, vals = [0], [], []
    for r in range(n_prompt_tokens - 1):
        toks = rows.get(r + 1, [])
        cols += list(range(len(toks)))
        vals += [int(t) for t in toks]
        crow.append(len(vals))
    bad = [p for p in rows if not 1 <= p <= n_prompt_tokens - 1]
    if bad:
        raise ValueError(f"positions {bad} outside 1..{n_prompt_tokens - 1}")
    return types.TensorData(data=np.array(vals, dtype=np.int64), dtype="int64", shape=[n_prompt_tokens - 1, k],
                            sparse_crow_indices=crow, sparse_col_indices=cols)


def split_thinking(tokens: list[int], close_id: int, stop_ids: set[int]) -> tuple[list[int], list[int], bool]:
    """Split generated tokens into (thinking, answer, thinking_closed). A trailing stop token is dropped."""
    if tokens and tokens[-1] in stop_ids:
        tokens = tokens[:-1]
    if close_id in tokens:
        i = tokens.index(close_id)
        return tokens[:i], tokens[i + 1:], True
    return tokens, [], False


class TinkerModel:
    """A base model or a saved adapter on Tinker, in one thinking mode."""

    def __init__(self, model_cfg: dict, mode: str, budget=None, job: str = "unnamed"):
        import tinker
        from tinker_cookbook import renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        from .tinker_budget import Budget

        self.budget, self.job = budget or Budget(), job
        self.price_id = model_cfg["base_model"]
        self.cfg, self.mode = model_cfg, mode
        self.tok = get_tokenizer(model_cfg["base_model"])
        name = model_cfg.get("renderers", RENDERERS)[mode]
        self.renderer_name = name
        self.renderer = renderers.get_renderer(name, self.tok)
        self.stop_ids = [int(s) for s in self.renderer.get_stop_sequences()]
        self.close_id = self.tok.encode(THINK_CLOSE, add_special_tokens=False)[0]
        service = tinker.ServiceClient()   # reads TINKER_API_KEY or the stored login
        if model_cfg.get("model_path"):    # a fine-tuned adapter: tinker://...
            self.client = service.create_sampling_client(model_path=model_cfg["model_path"]).result()
        else:
            self.client = service.create_sampling_client(base_model=model_cfg["base_model"]).result()

    def _call(self, ids: list[int], params, **kw):
        """Every request goes through here: the budget is checked first, and nothing is sent once it is reached."""
        from tinker import types

        self.budget.check(self.price_id)
        return self.client.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=params, **kw), len(ids)

    def _done(self, fut_and_len):
        """Collect a result and write its real token counts to the ledger."""
        fut, n_prompt = fut_and_len
        res = fut.result()
        hit = int(res.prompt_cache_hit_tokens or 0)
        self.budget.record(self.job, self.price_id, {"prefill": n_prompt - hit, "cached_prefill": hit,
                                                     "sample": len(res.sequences[0].tokens)})
        return res

    def info(self) -> dict:
        import tinker
        import tinker_cookbook

        return {"backend": "tinker", "base_model": self.cfg["base_model"], "model_path": self.cfg.get("model_path"),
                "renderer": self.renderer_name, "mode": self.mode, "tinker_sdk": tinker.__version__,
                "tinker_cookbook": getattr(tinker_cookbook, "__version__", "unknown")}

    def list_token_ids(self, entries: list) -> list[int]:
        """Same rule as the local backend: first token of the bare and the space-prefixed form of each string."""
        ids: list[int] = []
        for e in entries:
            if isinstance(e, int):
                ids.append(e)
                continue
            for form in (e, " " + e):
                enc = self.tok.encode(form, add_special_tokens=False)
                if enc:
                    ids.append(enc[0])
        return sorted(set(ids))

    def perplexity(self, text: str, window: int, max_windows: int) -> dict:
        """Perplexity over the first `max_windows` non-overlapping windows, from prompt log-probabilities."""
        ids = self.tok.encode(text, add_special_tokens=False)
        chunks = [ids[i:i + window] for i in range(0, len(ids) - 1, window)][:max_windows]
        chunks = [c for c in chunks if len(c) >= 2]
        futs = [self._call(c, self._params(1), include_prompt_logprobs=True) for c in chunks]
        nll, count = 0.0, 0
        for c, f in zip(chunks, futs, strict=True):
            lp = self._done(f).prompt_logprobs_np[1:len(c)]
            nll -= float(np.nansum(lp))
            count += len(c) - 1
        return {"perplexity": float(np.exp(nll / count)), "n_tokens": count, "n_windows": len(chunks)}

    def prompt(self, user_text: str) -> Prompt:
        return build_prompt(self.renderer, self.tok, user_text, self.mode)

    def _params(self, max_tokens: int, stop: list[int] | None = None):
        from tinker import types

        return types.SamplingParams(max_tokens=max_tokens, temperature=0.0, seed=self.cfg.get("seed", 42),
                                    stop=stop if stop is not None else self.stop_ids)

    # -- first token -------------------------------------------------------------------------------------
    def first_token_topk(self, texts: list[str], k: int = TOPK) -> list[dict]:
        """Top-k log-probabilities of the token at the mode's position, one request per prompt.

        Tinker allows k above 20 as long as max_tokens x k <= 1000, so a one-token read can return the top 1,000
        (seen on the free tier, 30 Nov 2026). Positions the server leaves empty carry a sentinel and are dropped."""
        if k > MAX_TOPK_SINGLE_TOKEN:
            raise ValueError(f"top-k {k} exceeds Tinker's limit of {MAX_TOPK_SINGLE_TOKEN} for a one-token read")
        futs = [self._call(self.prompt(t).ids, self._params(1), topk_sample_logprobs=k) for t in texts]
        out = []
        for f in futs:
            top = self._done(f).sequences[0].topk_logprobs_np
            keep = top.logprobs[0] > -9999
            out.append({"topk_ids": top.token_ids[0][keep].tolist(), "topk_logprobs": top.logprobs[0][keep].astype(float).tolist()})
        return out

    def first_token_list_logprobs(self, texts: list[str], token_ids: list[int]) -> np.ndarray:
        """Exact log-probabilities of `token_ids` at the mode's position, shape [n, len(token_ids)].

        The position must be a prompt position to be scored, so one placeholder token is appended after it
        (brief, section 9, "Exact scores on Tinker")."""
        placeholder = self.stop_ids[0]
        futs = []
        for t in texts:
            ids = self.prompt(t).ids + [placeholder]
            futs.append(self._call(ids, self._params(1), target_prompt_logprobs=target_tensor(len(ids), {len(ids) - 1: token_ids})))
        return np.stack([self._done(f).target_prompt_logprobs.to_numpy()[-1, :len(token_ids)] for f in futs])

    # -- generation --------------------------------------------------------------------------------------
    def _sample(self, ids: list[int], max_tokens: int, stop: list[int]):
        return self._call(ids, self._params(max_tokens, stop), topk_sample_logprobs=TOPK)

    @staticmethod
    def _unpack(seq) -> dict:
        top = seq.topk_logprobs_np
        return {"token_ids": seq.tokens, "logprobs": seq.logprobs, "topk_ids": top.token_ids.tolist(),
                "topk_logprobs": top.logprobs.astype(float).tolist(), "stop_reason": str(seq.stop_reason)}

    def generate(self, texts: list[str], max_answer_tokens: int, max_thinking_tokens: int,
                 prefixes: list[list[int]] | None = None) -> list[dict]:
        """Greedy decoding. Thinking off: one call. Thinking on: two calls, so the thinking cap and the answer
        cap are separate. If thinking reaches its cap the closing tag is forced, and the row records it.

        prefixes (thinking off only): answer tokens already written, for example by the original model. This model
        continues after them, and the returned tokens are prefix + continuation. Prefix positions carry no
        log-probability from this model."""
        prompts = [self.prompt(t) for t in texts]
        if self.mode == "nothink":
            pre = prefixes or [[] for _ in prompts]
            futs = [self._sample(p.ids + x, max(1, max_answer_tokens - len(x)), self.stop_ids) for p, x in zip(prompts, pre, strict=True)]
            out = []
            for f, x in zip(futs, pre, strict=True):
                o = self._unpack(self._done(f).sequences[0])
                out.append({**o, "token_ids": x + o["token_ids"], "logprobs": [float("nan")] * len(x) + list(o["logprobs"]),
                            "topk_ids": [[] for _ in x] + o["topk_ids"], "topk_logprobs": [[] for _ in x] + o["topk_logprobs"],
                            "n_prefix_tokens": len(x), "thinking": None, "thinking_capped": False})
            return out
        if prefixes:
            raise NotImplementedError("prefixes are only supported with thinking off")
        think = [self._unpack(self._done(f).sequences[0])
                 for f in [self._sample(p.ids, max_thinking_tokens, [self.close_id, *self.stop_ids]) for p in prompts]]
        second = []
        for p, th in zip(prompts, think, strict=True):
            body, _, _ = split_thinking(th["token_ids"], self.close_id, set(self.stop_ids))
            # Capped means the thinking call ran out of tokens before the model closed the block itself.
            th["thinking_tokens"], th["closed"] = body, "length" not in th["stop_reason"].lower()
            second.append(self._sample(p.ids + body + [self.close_id], max_answer_tokens, self.stop_ids))
        out = []
        for th, f in zip(think, second, strict=True):
            ans = self._unpack(self._done(f).sequences[0])
            out.append({**ans, "thinking": th, "thinking_capped": not th["closed"]})
        return out

    # -- re-scoring --------------------------------------------------------------------------------------
    def rescore(self, prompt_ids: list[int], continuation: list[int], lists: dict[str, list[int]]) -> list[dict]:
        """Exact token-list scores at every position of fixed text (own or forced), in one prefill."""
        from scipy.special import logsumexp

        union = sorted({t for ids in lists.values() for t in ids})
        ids = prompt_ids + continuation
        rows = {len(prompt_ids) + i: union for i in range(len(continuation))}
        res = self._done(self._call(ids, self._params(1), include_prompt_logprobs=True,
                                    target_prompt_logprobs=target_tensor(len(ids), rows)))
        scores = res.target_prompt_logprobs.to_numpy()
        col = {t: j for j, t in enumerate(union)}
        out = []
        for i, tid in enumerate(continuation):
            pos = len(prompt_ids) + i
            row = {"pos": i, "token_id": tid, "token_logprob": float(res.prompt_logprobs_np[pos])}
            for name, lst in lists.items():
                row[f"{name}_lse"] = float(logsumexp(scores[pos - 1, [col[t] for t in lst]])) if lst else float("nan")
            out.append(row)
        return out
