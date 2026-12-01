#!/bin/bash
# 2-bit HQQ Mistral, answers first. The perplexity step (inside first_token) reset the NVIDIA driver three times on
# 1 Dec, so generation and the evaluation-prompt read run before it; perplexity is retried last and may fail alone.
uv sync --extra dev --extra data --extra cuda 2>&1 | tail -1
uv run python scripts/run_variant.py --config configs/track_a/mistral7b-hqq2.yaml generate first_token_eval || exit 1
CUDA_LAUNCH_BLOCKING=1 uv run python scripts/first_token.py --config configs/track_a/mistral7b-hqq2.yaml || echo "perplexity step failed again; answers are saved"
