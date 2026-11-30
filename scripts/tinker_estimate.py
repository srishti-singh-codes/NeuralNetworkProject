"""Print the estimated Tinker tokens and cost for Track B before anything is launched.
Usage: uv run python scripts/tinker_estimate.py [--model Qwen/Qwen3-8B] [--variants 5] [--epochs 2]"""
import argparse

from fta.config import REPO
from fta.io import read_jsonl
from fta.tinker_backend import RENDERERS, build_prompt
from fta.tinker_cost import dollars, fetch_prices, sampling_plan, training_plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--variants", type=int, default=5, help="fine-tuned variants, besides the original and its rerun")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-answer", type=int, default=256)
    ap.add_argument("--max-thinking", type=int, default=1000)
    a = ap.parse_args()

    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(a.model)
    price = fetch_prices()[a.model]
    prompts = read_jsonl(REPO / "data" / "prompts.jsonl")
    print(f"model {a.model}; prices per million tokens: {price}")
    total = {1.0: 0.0, 0.5: 0.0}
    for mode in ("nothink", "think"):
        r = renderers.get_renderer(RENDERERS[mode], tok)
        n = {s: sum(len(build_prompt(r, tok, p["text"], mode).ids) for p in prompts if (p["split"] == "eval") == (s == "eval"))
             for s in ("probe", "eval")}
        n_eval = sum(p["split"] == "eval" for p in prompts)
        for fill in (1.0, 0.5):
            t = sampling_plan(n["probe"], n["eval"], n_eval, mode=mode, max_answer=a.max_answer,
                              max_thinking=a.max_thinking, fill=fill)
            per_model = dollars(t, price)
            n_models = a.variants + 2          # original, its rerun, and the variants
            total[fill] += per_model * n_models
            label = "upper bound (every response at its cap)" if fill == 1.0 else "half-cap scenario"
            print(f"  sampling, {mode:7s}, {label}: {sum(t.values()) / 1e6:6.2f}M tokens, ${per_model:5.2f} per model, "
                  f"${per_model * n_models:6.2f} for {n_models} models")
    train = 0.0
    for name, epochs in (("alpaca5k", a.epochs), ("gsm8k2k", a.epochs)):
        ex = read_jsonl(REPO / "data" / "finetune" / f"{name}.jsonl")
        toks = [len(tok.encode(e["prompt"] + "\n" + e["response"], add_special_tokens=False)) + 12 for e in ex]
        sets = {"alpaca5k": [("alpaca5k", toks), ("alpaca1k", [t for t, e in zip(toks, ex) if e.get("in_1k")])],
                "gsm8k2k": [("gsm8k2k", toks)]}[name]
        for label, tk in sets:
            c = dollars(training_plan(sum(tk), epochs), price)
            train += c
            print(f"  training {label}: {sum(tk) / 1e6:5.2f}M tokens x {epochs:g} epochs = ${c:5.2f}")
    print(f"  training total for these three runs: ${train:.2f} (two further fine-tunes are not chosen yet)")
    print(f"TOTAL sampling + training: ${total[0.5] + train:.2f} (half-cap) to ${total[1.0] + train:.2f} (upper bound)")
    print("Not included: a second model, retries, and anything rerun.")


if __name__ == "__main__":
    main()
