"""How were the fine-tuning examples rendered: with a thinking block, an empty one, or none?

Matters for reading the thinking-on result (the fine-tune "thinks" for one token). Renders every training example of
each run exactly as scripts/tinker_finetune.py did (same renderer, no API call, no model) and looks at the text between
the assistant tag and the answer. Writes results/sanity/training_template.csv.

    uv run python scripts/check_training_template.py
"""
from __future__ import annotations

import pandas as pd
import yaml

from fta import tinker_train as t
from fta.config import REPO, rp

TAG = "<|im_start|>assistant\n"


def main() -> None:
    from tinker_cookbook import renderers
    from tinker_cookbook.supervised.data import conversation_to_datum
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    runs = yaml.safe_load(rp("configs/track_b/finetunes.yaml").read_text(encoding="utf-8"))["runs"]
    rows = []
    for name in runs:
        run = t.load_run(name)
        if not rp(run["data"]).exists():
            print(f"{name}: {run['data']} is not on this machine; skipped")
            continue
        tok = get_tokenizer(run["base_model"])
        renderer = renderers.get_renderer(run["renderer"], tok)
        what = renderers.TrainOnWhat(run["train_on"])
        kinds: dict[str, int] = {}
        for e in t.load_examples(run):
            d = conversation_to_datum([{"role": "user", "content": e["prompt"]}, {"role": "assistant", "content": e["response"]}],
                                      renderer, run["max_length"], what)
            text = tok.decode(d.model_input.to_ints())
            after = text[text.rfind(TAG) + len(TAG):]
            if after.startswith("<think>\n\n</think>"):
                kind = "empty thinking block"
            elif after.startswith("<think>"):
                kind = "thinking block with text"
            else:
                kind = "no thinking block"
            kinds[kind] = kinds.get(kind, 0) + 1
        for kind, n in kinds.items():
            rows.append({"run": name, "renderer": run["renderer"], "examples": sum(kinds.values()), "assistant_turn_starts_with": kind, "n": n})
    df = pd.DataFrame(rows)
    out = REPO / "results" / "sanity" / "training_template.csv"
    df.to_csv(out, index=False)
    print(df.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
