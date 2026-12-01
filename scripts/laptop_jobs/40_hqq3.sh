#!/bin/bash
# 3-bit HQQ Mistral: first-token pass, generation, and the first-token read on the evaluation prompts.
uv sync --extra dev --extra data --extra cuda 2>&1 | tail -1
bash scripts/laptop_jobs/stages.sh configs/track_a/mistral7b-hqq3.yaml first_token generate first_token_eval
