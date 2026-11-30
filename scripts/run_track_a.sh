#!/bin/bash
# Track A on this machine: first-token pass and generation for the variants named on the command line.
# Resumable: run it again to continue. Usage: scripts/run_track_a.sh mistral7b-kv4 mistral7b-kv4-keys ...
set -u
cd "$(dirname "$0")/.."
for v in "$@"; do
  for stage in first_token generate; do
    echo "== $v $stage $(date '+%F %T')"
    uv run python scripts/$stage.py --config configs/track_a/$v.yaml || { echo "FAILED $v $stage"; exit 1; }
  done
done
echo "== all done $(date '+%F %T')"
