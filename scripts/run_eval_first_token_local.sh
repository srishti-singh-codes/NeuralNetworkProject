#!/bin/bash
# First-token pass on the evaluation prompts for the local Track A runs. Waits for anything else using the GPU.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "scripts/finish_level1.sh" >/dev/null || pgrep -f "scripts/run_local_qwen_check.sh" >/dev/null; do sleep 30; done
for v in mistral7b-fp16 mistral7b-fp16-rerun mistral7b-kv8 mistral7b-kv4 mistral7b-kv4-keys mistral7b-kv2; do
  echo "== $v first_token_eval $(date '+%F %T')"
  uv run python scripts/first_token_eval.py --config configs/track_a/$v.yaml || { echo "FAILED $v"; exit 1; }
done
echo "== all done $(date '+%F %T')"
