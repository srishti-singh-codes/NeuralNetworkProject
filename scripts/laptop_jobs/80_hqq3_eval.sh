#!/bin/bash
# 3-bit HQQ: finish the first-token read on the evaluation prompts (stopped at 20 of 63 batches by a GPU driver error; resumes).
uv run python scripts/run_variant.py --config configs/track_a/mistral7b-hqq3.yaml first_token_eval
