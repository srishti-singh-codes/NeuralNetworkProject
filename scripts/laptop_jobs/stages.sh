#!/bin/bash
# usage: stages.sh <variant config> <stage> [<stage> ...]   Runs the stages in order and stops at the first failure.
# FTA_PY selects another interpreter (the GPTQ/AWQ variants need their own environment); default is the project's.
cfg=$1; shift
for stage in "$@"; do
  ${FTA_PY:-uv run python} scripts/$stage.py --config "$cfg" || { echo "FAILED $stage"; exit 1; }
  echo "== $stage done $(date '+%F %T')"
done
