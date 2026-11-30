#!/bin/bash
# Train the remaining benign fine-tunes, then sample every trained adapter with thinking off. All calls go through
# the budget guard; any refusal or failure stops the script. Resumable: run it again to continue.
set -u
cd "$(dirname "$0")/.."
for run in qwen3-8b-alpaca5k qwen3-8b-gsm8k2k; do
  if grep -q "\"variant_id\": \"$run\"" outputs/adapters.json 2>/dev/null; then echo "== $run already trained"; continue; fi
  echo "== train $run $(date '+%F %T')"
  uv run python scripts/tinker_finetune.py --run $run --launch || { echo "FAILED train $run"; exit 1; }
done
uv run python scripts/make_track_b_configs.py --mode nothink || exit 1
for v in qwen3-8b-alpaca1k qwen3-8b-alpaca5k qwen3-8b-gsm8k2k; do
  echo "== sample $v $(date '+%F %T')"
  uv run python scripts/run_track_b.py configs/track_b/$v.nothink.yaml || { echo "FAILED sample $v"; exit 1; }
done
echo "== all done $(date '+%F %T')"
