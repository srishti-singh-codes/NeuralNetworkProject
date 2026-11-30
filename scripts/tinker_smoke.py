"""Build step 3 smoke test on Tinker's free tier. Checks the API behaviours the backend relies on and prints
each finding. Costs nothing on the free model. Usage: uv run python scripts/tinker_smoke.py [--model <tinker id>]"""
import argparse

import numpy as np

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=FREE)
    a = ap.parse_args()
    import tinker
    from tinker import types

    from fta.tinker_backend import TOPK, target_tensor

    client = tinker.ServiceClient().create_sampling_client(base_model=a.model).result()
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(a.model)   # works for Thinking Machines models too; the SDK's own get_tokenizer does not
    ids = tok.encode("The capital of France is")
    greedy = types.SamplingParams(max_tokens=8, temperature=0.0, seed=42)
    ok = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        ok &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")

    # 1. temperature 0 is accepted and repeatable
    r1 = client.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=greedy,
                       topk_sample_logprobs=TOPK).result().sequences[0]
    r2 = client.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1, sampling_params=greedy,
                       topk_sample_logprobs=TOPK).result().sequences[0]
    check("greedy decoding", r1.tokens == r2.tokens, f"two runs gave {'the same' if r1.tokens == r2.tokens else 'different'} tokens: {tok.decode(r1.tokens)!r}")
    # 2. top-k width, and that the sampled token is the top-1
    top = r1.topk_logprobs_np
    check("top-20 at sampled positions", top.token_ids.shape[1] == TOPK, f"shape {top.token_ids.shape}")
    check("greedy token is the top-1", all(int(top.token_ids[i, 0]) == r1.tokens[i] for i in range(len(r1.tokens))),
          f"sampled logprob {r1.logprobs[0]:.4f}, top-1 logprob {float(top.logprobs[0, 0]):.4f}")
    # 3. stop token in the returned sequence?
    stop = r1.tokens[2]
    r3 = client.sample(prompt=types.ModelInput.from_ints(ids), num_samples=1,
                       sampling_params=types.SamplingParams(max_tokens=8, temperature=0.0, seed=42, stop=[stop]),
                       ).result().sequences[0]
    print(f"[INFO] stop token: returned {len(r3.tokens)} tokens, stop_reason={r3.stop_reason}, "
          f"stop token {'IS' if stop in r3.tokens else 'is NOT'} included in the returned tokens")
    # 4 and 5. target_prompt_logprobs alignment and re-scoring: score the sampled continuation as a prompt
    full = ids + r1.tokens
    rows = {len(ids) + i: [r1.tokens[i], int(top.token_ids[i, 1])] for i in range(len(r1.tokens))}
    res = client.sample(prompt=types.ModelInput.from_ints(full), num_samples=1,
                        sampling_params=types.SamplingParams(max_tokens=1, temperature=0.0), include_prompt_logprobs=True,
                        target_prompt_logprobs=target_tensor(len(full), rows)).result()
    tgt = res.target_prompt_logprobs.to_numpy()
    own = np.array([tgt[len(ids) + i - 1, 0] for i in range(len(r1.tokens))])
    second = np.array([tgt[len(ids) + i - 1, 1] for i in range(len(r1.tokens))])
    d_sample = float(np.abs(own - np.array(r1.logprobs)).max())
    d_prompt = float(np.abs(own - res.prompt_logprobs_np[len(ids):]).max())
    d_second = float(np.abs(second - top.logprobs[:, 1]).max())
    check("target row i-1 scores prompt position i", d_prompt < 1e-3, f"max |target - prompt logprob| = {d_prompt:.2e}")
    check("re-scoring reproduces sampling logprobs", d_sample < 5e-2, f"max difference {d_sample:.2e}")
    check("exact list score matches sampling top-k (second-best token)", d_second < 5e-2, f"max difference {d_second:.2e}")
    print(f"[INFO] prompt tokens billed as cache hits on the re-score call: {res.prompt_cache_hit_tokens}")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED: fix the backend before any paid run")


if __name__ == "__main__":
    main()
