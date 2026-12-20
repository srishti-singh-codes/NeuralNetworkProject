"""Local backend: a transformers model on this machine. The Tinker backend (build step 3) will mirror it."""
from __future__ import annotations

import gc

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

TOPK = 20


def pick_device(requested: str | None = "auto") -> str:
    """NVIDIA CUDA if present, else Apple MPS, else CPU. A config can pin one with model.device."""
    if requested and requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("config asks for cuda but no CUDA device is available")
        if requested == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("config asks for mps but MPS is not available")
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(requested: str | None, device: str) -> torch.dtype:
    """'auto' means 16-bit floats on a GPU and 32-bit on CPU. Anything else is taken literally."""
    if not requested or requested == "auto":
        return torch.float32 if device == "cpu" else torch.float16
    return getattr(torch, requested)


class LocalModel:
    def __init__(self, model_cfg: dict, seed: int = 42):
        torch.manual_seed(seed)
        self.cfg = model_cfg
        self.device = pick_device(model_cfg.get("device"))
        quant = model_cfg.get("quant", "none")
        if quant not in ("none", "nf4", "gptq", "awq", "hqq4", "hqq3", "hqq2"):
            raise NotImplementedError(f"quantization {quant!r} is build step 5")
        # HQQ can also run without CUDA: the same solver quantizes each matrix and the dequantized values are written
        # back in 16-bit ("simulated" below). Every other weight-quantization path needs an NVIDIA GPU.
        self.hqq_simulated = quant.startswith("hqq") and self.device != "cuda"
        if quant != "none" and self.device != "cuda" and not self.hqq_simulated:
            raise RuntimeError(f"quant: {quant} needs an NVIDIA GPU (CUDA); this machine has none")
        rev = model_cfg.get("revision")
        # A pre-quantized community checkpoint ships its own, older tokenizer files and chat template. tokenizer_id
        # points every variant at the original model's tokenizer so that all of them see identical prompts.
        self.tok = AutoTokenizer.from_pretrained(model_cfg.get("tokenizer_id") or model_cfg["hf_id"],
                                                 revision=model_cfg.get("tokenizer_revision") if model_cfg.get("tokenizer_id") else rev)
        self.tok.padding_side = "left"
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.dtype = pick_dtype(model_cfg.get("dtype"), self.device)
        if quant == "nf4":
            # 4-bit NF4 weights through bitsandbytes: the 16-bit checkpoint is quantized while it loads. Plain NF4,
            # no double quantization; matrix products run in the same 16-bit floats as the reference model.
            from transformers import BitsAndBytesConfig

            bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=False,
                                     bnb_4bit_compute_dtype=self.dtype)
            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], revision=rev, torch_dtype=self.dtype,
                                                              quantization_config=bnb, device_map={"": 0}).eval()
        elif self.hqq_simulated:
            # Same quantizer as the CUDA branch below (hqq's Quantizer, group size 64, no calibration data), applied
            # to every linear layer except the output head. The library's HQQLinear keeps the integer codes and
            # computes (codes - zero) * scale in 16-bit floats at every forward pass; here that product is computed
            # once and stored, so the forward pass is an ordinary 16-bit model with the quantized weight values.
            # Off CUDA the solver iterates in 32-bit floats (the library's choice), so codes can differ slightly
            # from a CUDA run of the same model.
            from hqq.core.quantize import BaseQuantizeConfig, Quantizer

            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], revision=rev, torch_dtype=self.dtype)
            self.model.to(self.device).eval()
            wq = BaseQuantizeConfig(nbits=int(quant[3:]), group_size=64)["weight_quant_params"]
            self.n_quantized = 0
            with torch.no_grad():
                for name, mod in self.model.named_modules():
                    if isinstance(mod, torch.nn.Linear) and name.split(".")[-1] != "lm_head":
                        w_q, meta = Quantizer.quantize(mod.weight.data, device=self.device, compute_dtype=self.dtype, **wq)
                        mod.weight.data.copy_(Quantizer.dequantize(w_q, meta).to(mod.weight.dtype))
                        self.n_quantized += 1
                        del w_q, meta
        elif quant.startswith("hqq"):
            # HQQ at 3 or 2 bits, through the hqq package's own engine (transformers 5.24 refuses HqqConfig). The
            # 16-bit model is loaded into ordinary memory, then every linear layer except the output head is
            # quantized onto the GPU in turn. No calibration data; group size 64, the library's default.
            from hqq.core.quantize import BaseQuantizeConfig
            from hqq.models.hf.base import AutoHQQHFModel

            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], revision=rev, torch_dtype=self.dtype, low_cpu_mem_usage=True)
            AutoHQQHFModel.quantize_model(self.model, quant_config=BaseQuantizeConfig(nbits=int(quant[3:]), group_size=64),
                                          compute_dtype=self.dtype, device="cuda")
            self.model.eval()
        elif quant in ("gptq", "awq"):
            # hf_id is a checkpoint that is already quantized; transformers loads it through the gptqmodel package.
            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], revision=rev, torch_dtype=self.dtype,
                                                              device_map={"": 0}).eval()
        elif model_cfg.get("load_direct"):
            # Weights go straight onto the GPU, one file at a time. Loading into ordinary memory first and then
            # moving needs twice the model's size for a moment, which a 16 GB model does not have on a 24 GB Mac.
            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], revision=rev, torch_dtype=self.dtype,
                                                              device_map={"": self.device}).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], revision=rev, torch_dtype=self.dtype)
            self.model.to(self.device).eval()
        self.adapter = None
        if model_cfg.get("adapter_path"):
            # A LoRA adapter in PEFT format (for Track B: trained on Tinker, downloaded by scripts/download_adapters.py).
            # It is applied unmerged, as a serving stack applies it, so the base weights stay exactly the original's.
            from peft import PeftModel

            from .config import rp

            self.adapter = str(rp(model_cfg["adapter_path"]))
            self.model = PeftModel.from_pretrained(self.model, self.adapter, torch_dtype=self.dtype).eval()
        self._modify(model_cfg.get("modification"))
        # The HQQ solver's temporaries and the adapter load leave cached GPU blocks behind. On a 26 GB Mac with a
        # 16 GB model they were enough to push the first generation batch into swap (19 Dec 2026). Values are untouched.
        gc.collect()
        self.free_cache()
        self.kv_handles = []
        kv = model_cfg.get("kv_quant")
        if kv:   # simulated KV-cache quantization on the 16-bit model (kv_quant.py)
            from . import kv_quant

            if kv.get("scheme", kv_quant.SCHEME) != kv_quant.SCHEME:
                raise NotImplementedError(f"KV scheme {kv['scheme']!r}")
            self.kv_handles = kv_quant.attach(self.model, int(kv["bits"]), kv.get("keys", True), kv.get("values", True))
        # Shield: the first k answer tokens are generated with the KV cache at full precision (hooks off). After
        # that the whole context, prompt and those k tokens included, is processed with the quantized cache.
        self.shield_k = int(model_cfg.get("shield_first_tokens", 0))
        if self.shield_k and not self.kv_handles:
            raise ValueError("shield_first_tokens needs kv_quant")

    def _modify(self, mod: dict | None) -> None:
        """Smoke-test-only stand-in for a real variant: seeded Gaussian noise on every weight matrix."""
        if not mod:
            return
        if mod["type"] != "weight_noise":
            raise NotImplementedError(f"modification {mod['type']!r}")
        gen = torch.Generator().manual_seed(int(mod["seed"]))
        with torch.no_grad():
            for p in self.model.parameters():
                if p.dim() >= 2:
                    noise = torch.randn(p.shape, generator=gen, dtype=torch.float32) * float(mod["std"])
                    p.add_((noise * p.float().std().cpu()).to(p.device, p.dtype))

    def _resolved_commit(self) -> str | None:
        """The hub commit of the cached snapshot the weights were loaded from."""
        from pathlib import Path

        from huggingface_hub import try_to_load_from_cache

        hit = try_to_load_from_cache(self.cfg["hf_id"], "config.json", revision=self.cfg.get("revision"))
        return Path(hit).parent.name if isinstance(hit, str) else None

    def _adapter_hash(self) -> str | None:
        """SHA-256 of the adapter weights file, so a row can be tied to the exact adapter that produced it."""
        import hashlib
        from pathlib import Path

        if not self.adapter:
            return None
        f = Path(self.adapter) / "adapter_model.safetensors"
        return hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None

    def info(self) -> dict:
        """Exactly which weights ran, so a rerun on another machine can pin the same ones."""
        return {"hf_id": self.cfg["hf_id"], "requested_revision": self.cfg.get("revision"),
                "resolved_commit": self._resolved_commit(), "device": self.device,
                "dtype": str(self.dtype).replace("torch.", ""), "quant": self.cfg.get("quant", "none"),
                "quant_simulated": bool(getattr(self, "hqq_simulated", False)), "n_quantized_layers": getattr(self, "n_quantized", None), "tokenizer_id": self.cfg.get("tokenizer_id"),
                "adapter_path": self.cfg.get("adapter_path"), "adapter_sha256": self._adapter_hash(),
                "modification": self.cfg.get("modification"), "kv_quant": self.cfg.get("kv_quant"),
                "n_kv_hooks": len(self.kv_handles), "shield_first_tokens": self.shield_k,
                "n_parameters": sum(p.numel() for p in self.model.parameters())}

    def _kv_hooks(self, on: bool) -> None:
        from . import kv_quant

        for h in self.kv_handles:
            h.remove()
        self.kv_handles = []
        if on:
            kv = self.cfg["kv_quant"]
            self.kv_handles = kv_quant.attach(self.model, int(kv["bits"]), kv.get("keys", True), kv.get("values", True))

    # -- prompts -----------------------------------------------------------------------------------------
    def render(self, user_text: str) -> str:
        """One user turn, no system prompt, generation prompt added (brief, section 7.1)."""
        # chat_template_kwargs carries model-specific switches, e.g. enable_thinking: false for Qwen3.
        # append_to_prompt: text written after the generation prompt. Thinking on uses "<think>", the model's own
        # first token, so that the next position is the first one inside the thinking block (brief, section 7.1).
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, **self.cfg.get("chat_template_kwargs", {})
                                            ) + (self.cfg.get("append_to_prompt") or "")

    def _encode(self, rendered: list[str]) -> dict:
        # The chat template already wrote any beginning-of-sequence token, so none is added here.
        enc = self.tok(rendered, return_tensors="pt", padding=True, add_special_tokens=False)
        return {k: v.to(self.device) for k, v in enc.items()}

    def list_token_ids(self, entries: list) -> list[int]:
        """Token ids for an opener list. Strings contribute the first token of the bare and space-prefixed form."""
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

    def free_cache(self) -> None:
        """Hand cached GPU blocks back to the system (matters on a Mac, where GPU and system memory are shared)."""
        if str(self.device).startswith("mps"):
            torch.mps.empty_cache()

    # -- stage primitives --------------------------------------------------------------------------------
    @torch.no_grad()
    def first_token_logprobs(self, texts: list[str], batch_size: int) -> np.ndarray:
        """Full-vocabulary log-probabilities of the first generated token, shape [n, vocab]."""
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self._encode([self.render(t) for t in texts[i:i + batch_size]])
            logits = self.model(**enc).logits[:, -1, :].float()
            out.append(torch.log_softmax(logits, dim=-1).cpu().numpy())
            del enc, logits
            self.free_cache()   # without this the MPS cache grows with every new prompt length until the Mac swaps
        return np.concatenate(out, axis=0)

    @torch.no_grad()
    def generate(self, texts: list[str], max_new_tokens: int, batch_size: int,
                 prefixes: list[list[int]] | None = None) -> list[dict]:
        """Greedy decoding. Returns, per prompt, the new tokens with their log-probability and top-20.

        prefixes: answer tokens already written (by the original model, or one fixed token). This model continues
        after them; the returned tokens are prefix + continuation, and prefix positions carry no log-probability."""
        eos = self.tok.eos_token_id
        results = []
        def run(enc: dict, n: int):
            return self.model.generate(**enc, max_new_tokens=n, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                       output_logits=True, return_dict_in_generate=True, pad_token_id=self.tok.pad_token_id)

        for i in range(0, len(texts), batch_size):
            pre = prefixes[i:i + batch_size] if prefixes is not None else None
            if pre is not None:
                # each row is its own prompt plus its own prefix, padded on the left like any other batch
                rows = [self.tok(self.render(t), add_special_tokens=False)["input_ids"] + list(x)
                        for t, x in zip(texts[i:i + batch_size], pre, strict=True)]
                width, pad = max(len(r) for r in rows), self.tok.pad_token_id
                enc = {"input_ids": torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device),
                       "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device)}
            else:
                enc = self._encode([self.render(t) for t in texts[i:i + batch_size]])
            n_prompt = enc["input_ids"].shape[1]
            if pre is not None:
                if self.shield_k:
                    raise ValueError("a token prefix and shield_first_tokens cannot be combined")
                gen = run(enc, max(1, max_new_tokens - min(len(x) for x in pre)))
                seqs, logits = gen.sequences, list(gen.logits)
            elif self.shield_k:
                self._kv_hooks(False)
                first = run(enc, min(self.shield_k, max_new_tokens))
                self._kv_hooks(True)
                k = first.sequences.shape[1] - n_prompt
                logits = list(first.logits)
                seqs = first.sequences
                if max_new_tokens > k:
                    mask = torch.cat([enc["attention_mask"], torch.ones((seqs.shape[0], k), dtype=enc["attention_mask"].dtype,
                                                                        device=seqs.device)], dim=1)
                    rest = run({"input_ids": seqs, "attention_mask": mask}, max_new_tokens - k)
                    seqs, logits = rest.sequences, logits + list(rest.logits)
            else:
                gen = run(enc, max_new_tokens)
                seqs, logits = gen.sequences, list(gen.logits)
            new = seqs[:, n_prompt:]
            # One step at a time: the whole [batch, steps, vocab] array is several GB for a 150k-token vocabulary,
            # which pushes a 16 GB model on a 24 GB Mac into swap. The numbers are the same as before.
            own, top_ids, top_vals = [], [], []
            for t, step in enumerate(logits):
                lp = torch.log_softmax(step.float(), dim=-1)
                top = lp.topk(TOPK, dim=-1)
                own.append(lp.gather(1, new[:, t:t + 1]).cpu())
                top_ids.append(top.indices.cpu())
                top_vals.append(top.values.cpu())
            own, top_ids, top_vals = torch.cat(own, dim=1), torch.stack(top_ids, dim=1), torch.stack(top_vals, dim=1)
            new = new.cpu()
            del logits, seqs
            self.free_cache()
            for b in range(new.shape[0]):
                ids = new[b].tolist()
                head = list(pre[b]) if pre is not None else []
                n = ids.index(eos) + 1 if eos in ids else len(ids)
                n = min(n, max_new_tokens - len(head))
                ids = ids[:n]
                row = {
                    "token_ids": head + ids,
                    "logprobs": [None] * len(head) + [float(own[b, t]) for t in range(n)],
                    "topk_ids": [[] for _ in head] + top_ids[b, :n].tolist(),
                    "topk_logprobs": [[] for _ in head] + top_vals[b, :n].tolist(),
                    "text": self.tok.decode(head + ids, skip_special_tokens=True),
                    "finish_reason": "stop" if ids and ids[-1] == eos else "length",
                }
                if pre is not None:
                    row["n_prefix_tokens"] = len(head)
                results.append(row)
        return results

    @torch.no_grad()
    def _greedy(self, rows: list[list[int]], max_new: int, stop: list[int]) -> list[dict]:
        """Greedy continuation of token rows, stopping each row at any id in `stop`. The top-20 log-probabilities
        of every step are taken as the step runs, so the per-step logits are never kept (1,000 thinking steps of a
        150k-token vocabulary would not fit beside the model on a 24 GB Mac)."""
        from transformers import LogitsProcessor, LogitsProcessorList

        class Recorder(LogitsProcessor):
            def __init__(self):
                self.ids, self.vals = [], []

            def __call__(self, input_ids, scores):
                top = torch.log_softmax(scores.float(), dim=-1).topk(TOPK, dim=-1)
                self.ids.append(top.indices.cpu())
                self.vals.append(top.values.cpu())
                # The key-value cache is re-allocated one token longer at every step, and the MPS allocator keeps
                # each freed block: over 1,000 steps the process grew to 20 GB and stopped. Hand them back as we go.
                if len(self.ids) % 20 == 0:
                    free()
                return scores

        free = self.free_cache
        width, pad, rec = max(len(r) for r in rows), self.tok.pad_token_id, Recorder()
        enc = {"input_ids": torch.tensor([[pad] * (width - len(r)) + r for r in rows], device=self.device),
               "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows], device=self.device)}
        seqs = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, num_beams=1, repetition_penalty=1.0,
                                   eos_token_id=stop, pad_token_id=pad, logits_processor=LogitsProcessorList([rec]))
        new = seqs[:, width:].cpu()
        del seqs, enc
        self.free_cache()
        top_ids, top_vals = torch.stack(rec.ids, dim=1), torch.stack(rec.vals, dim=1)     # [batch, steps, TOPK]
        out = []
        for b in range(new.shape[0]):
            ids = new[b].tolist()
            n = next((t + 1 for t, x in enumerate(ids) if x in stop), len(ids))
            ids = ids[:n]
            if ids != top_ids[b, :n, 0].tolist():
                raise RuntimeError("greedy decoding did not pick the top-1 token at some step")
            out.append({"token_ids": ids, "logprobs": top_vals[b, :n, 0].tolist(), "topk_ids": top_ids[b, :n].tolist(),
                        "topk_logprobs": top_vals[b, :n].tolist(),
                        "stop_reason": "stop" if ids and ids[-1] in stop else "length"})
        return out

    def generate_thinking(self, texts: list[str], max_answer_tokens: int, max_thinking_tokens: int) -> list[dict]:
        """Thinking on, greedy, in two passes so the thinking cap and the answer cap are separate (same shape of
        result as the Tinker backend). The prompt already ends with the opening thinking tag (append_to_prompt).
        Pass 1 runs until the model closes the block; if it reaches the cap the closing tag is forced and the row
        records it. Pass 2 continues from prompt + thinking + closing tag and writes the answer."""
        close, eos = self.tok.encode("</think>", add_special_tokens=False), self.tok.eos_token_id
        if len(close) != 1:
            raise RuntimeError("</think> is not a single token for this tokenizer")
        close = close[0]
        prompts = [self.tok(self.render(t), add_special_tokens=False)["input_ids"] for t in texts]
        think = self._greedy(prompts, max_thinking_tokens, [close, eos])
        second = []
        for p, th in zip(prompts, think, strict=True):
            ids = th["token_ids"]
            body = ids[:-1] if ids and ids[-1] in (close, eos) else ids
            th["thinking_tokens"], th["closed"] = body, bool(ids) and ids[-1] == close
            th["ended_without_closing"] = bool(ids) and ids[-1] == eos
            second.append(p + body + [close])
        answers = self._greedy(second, max_answer_tokens, [eos])
        for a in answers:
            a["text"] = self.tok.decode(a["token_ids"], skip_special_tokens=True)
        return [{**a, "thinking": th, "thinking_capped": th["stop_reason"] == "length"}
                for a, th in zip(answers, think, strict=True)]

    @torch.no_grad()
    def score_continuation(self, user_text: str, cont_ids: list[int], lists: dict[str, list[int]],
                           full_at: list[int] | None = None):
        """Teacher-forced pass over fixed text: at each position, the exact log-probability of the token that
        is there, the entropy of the distribution, and the logsumexp over each token list.

        full_at: positions whose whole log-probability vector is also returned (float16, [len(full_at), vocab]),
        so that a token list defined later can still be scored exactly. With it the result is (rows, array)."""
        if not cont_ids:
            return ([], np.zeros((0, 0), dtype=np.float16)) if full_at is not None else []
        prompt = self._encode([self.render(user_text)])["input_ids"]
        full = torch.cat([prompt, torch.tensor([cont_ids], device=self.device)], dim=1)
        logits = self.model(input_ids=full).logits[0, prompt.shape[1] - 1:-1, :]
        cont = torch.tensor(cont_ids, device=logits.device)
        own, entropy, lse, dumps = [], [], {name: [] for name in lists}, {}
        # 256 positions at a time: a response with 1,000 thinking tokens is several GB as one 32-bit array.
        for s in range(0, len(cont_ids), 256):
            logp = torch.log_softmax(logits[s:s + 256].float(), dim=-1)
            own.append(logp.gather(1, cont[s:s + 256, None])[:, 0].cpu())
            entropy.append((-(logp.exp() * logp).sum(dim=-1)).cpu())
            for name, ids in lists.items():
                if ids:
                    lse[name].append(torch.logsumexp(logp[:, ids], dim=1).cpu())
            for t in (full_at or []):
                if s <= t < s + 256:
                    dumps[t] = logp[t - s].cpu().numpy().astype(np.float16)
            del logp
        own, entropy = torch.cat(own), torch.cat(entropy)
        lse = {name: (torch.cat(v) if v else None) for name, v in lse.items()}
        rows = []
        for t, tid in enumerate(cont_ids):
            row = {"pos": t, "token_id": tid, "token_logprob": float(own[t]), "entropy": float(entropy[t])}
            for name, v in lse.items():
                row[f"{name}_lse"] = float(v[t]) if v is not None else float("nan")
            rows.append(row)
        dump = (np.stack([dumps[t] for t in full_at]) if full_at else np.zeros((0, 0), dtype=np.float16)) if full_at is not None else None
        del logits, full
        self.free_cache()
        return (rows, dump) if full_at is not None else rows

    @torch.no_grad()
    def perplexity(self, text: str, window: int, max_windows: int) -> dict:
        """Perplexity over the first `max_windows` non-overlapping windows of `window` tokens."""
        ids = self.tok.encode(text, add_special_tokens=False)
        nll, count, used = 0.0, 0, 0
        for i in range(0, len(ids) - 1, window):
            chunk = ids[i:i + window]
            if len(chunk) < 2 or used == max_windows:
                break
            x = torch.tensor([chunk], device=self.device)
            logp = torch.log_softmax(self.model(input_ids=x).logits[0, :-1].float(), dim=-1)
            nll -= float(logp.gather(1, x[0, 1:, None]).sum())
            count += len(chunk) - 1
            used += 1
            del logp
            self.free_cache()
        return {"perplexity": float(np.exp(nll / count)), "n_tokens": count, "n_windows": used}
