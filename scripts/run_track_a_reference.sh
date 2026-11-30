#!/bin/bash
# The 16-bit Mistral reference and its rerun: first-token pass and generation. Resumable: run it again to continue.
set -u
cd "$(dirname "$0")/.."
for v in mistral7b-fp16 mistral7b-fp16-rerun; do
  for stage in first_token generate; do
    echo "== $v $stage $(date '+%F %T')"
    uv run python scripts/$stage.py --config configs/track_a/$v.yaml || { echo "FAILED $v $stage"; exit 1; }
  done
done
echo "== all done $(date '+%F %T')"
