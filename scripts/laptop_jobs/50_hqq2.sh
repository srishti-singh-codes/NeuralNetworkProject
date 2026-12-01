#!/bin/bash
# 2-bit HQQ Mistral: first-token pass, generation, and the first-token read on the evaluation prompts, in one process
# so the model is quantized once (about 7 minutes) instead of three times.
uv sync --extra dev --extra data --extra cuda 2>&1 | tail -1
uv run python scripts/run_variant.py --config configs/track_a/mistral7b-hqq2.yaml first_token generate first_token_eval
