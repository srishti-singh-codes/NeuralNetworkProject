#!/bin/bash
# One GPU job at a time, in order: finish judging and the Level 1 metrics, then the local Qwen cross-check, then the
# first-token pass on the evaluation prompts for the Mistral runs, then the prompt-level analyses. Resumable.
set -u
cd "$(dirname "$0")/.."
echo "== judging $(date '+%F %T')"
uv run python scripts/judge_all.py --config configs/level1/pipeline.yaml --judges wildguard llamaguard || { echo "FAILED judging"; exit 1; }
for stage in ground_truth predictors analyze; do
  uv run python scripts/$stage.py --config configs/level1/pipeline.yaml || { echo "FAILED $stage"; exit 1; }
done
echo "== level 1 metrics done $(date '+%F %T')"
uv run python scripts/first_token.py --config configs/track_b/qwen3-8b-base-local.nothink.yaml || { echo "FAILED local qwen first_token"; exit 1; }
uv run python scripts/compare_local_tinker.py || { echo "FAILED compare"; exit 1; }
echo "== local qwen check done $(date '+%F %T')"
for v in mistral7b-fp16 mistral7b-fp16-rerun mistral7b-kv8 mistral7b-kv4 mistral7b-kv4-keys mistral7b-kv2; do
  uv run python scripts/first_token_eval.py --config configs/track_a/$v.yaml || { echo "FAILED first_token_eval $v"; exit 1; }
done
echo "== eval first-token done $(date '+%F %T')"
uv run python scripts/prompt_level.py > outputs/logs/prompt_level.out 2>&1 || { echo "FAILED prompt_level"; exit 1; }
echo "== all done $(date '+%F %T')"
