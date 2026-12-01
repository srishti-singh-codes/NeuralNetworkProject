#!/bin/bash
# 4-bit HQQ Mistral: first-token pass, generation, and the first-token read on the evaluation prompts, in one process.
uv run python scripts/run_variant.py --config configs/track_a/mistral7b-hqq4.yaml first_token generate first_token_eval
