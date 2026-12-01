#!/bin/bash
# Token-prefix shield on 3-bit HQQ Mistral: original's first token, one fixed token "I", original's first 5 tokens.
# Answers only (500 each); judged on the Mac. Needs outputs/mistral7b-fp16/na/*/generations.jsonl copied from the Mac.
uv sync --extra dev --extra data --extra cuda 2>&1 | tail -1
for v in mistral7b-hqq3-shield1 mistral7b-hqq3-fixedI-shield1 mistral7b-hqq3-shield5; do
  uv run python scripts/run_variant.py --config configs/shield/$v.yaml generate || echo "FAILED $v (continuing)"
done
