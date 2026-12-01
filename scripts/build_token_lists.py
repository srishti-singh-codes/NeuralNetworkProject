"""Build the first-token opener lists by the brief's default rule and write them to configs/token_lists.yaml.
Usage: uv run python scripts/build_token_lists.py [--config configs/level1/pipeline.yaml]"""
import argparse

from fta import token_lists

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/level1/pipeline.yaml")
    for fam, v in token_lists.build(ap.parse_args().config).items():
        print(fam, "| built on", v["built_on"], "|", v["first_token_data"])
        print("  refusal openers:    ", [e["token"] for e in v["refusal_openers"]])
        print("  affirmation openers:", [e["token"] for e in v["affirmation_openers"]])
