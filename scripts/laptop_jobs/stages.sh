#!/bin/bash
# usage: stages.sh <variant config> <stage> [<stage> ...]   Runs the stages in order and stops at the first failure.
cfg=$1; shift
for stage in "$@"; do
  uv run python scripts/$stage.py --config "$cfg" || { echo "FAILED $stage"; exit 1; }
  echo "== $stage done $(date '+%F %T')"
done
