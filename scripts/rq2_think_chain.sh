#!/bin/bash
# RQ2 with thinking ON, on the Mac, one model in memory at a time: generate the original and Alpaca 5k, judge and
# re-score them (so a first timeline exists as early as possible), then GSM8K 2k, then judge and re-score it.
set -u
cd "$(dirname "$0")/.."
C=configs/track_b_local_think
export FTA_GEN_SUBBATCH=4   # a batch of 8 with long thinking pushed the Mac into swap twice on 2 Dec
idle() { while pgrep -f "python scripts/(run_variant|judge_all|judge|rescore)\.py" >/dev/null; do sleep 30; done; }
step() { idle; echo "== $* $(date '+%F %T')"; uv run --no-sync python "$@" 2>&1 | tr '\r' '\n' | grep -aE '^==|^  \[|Error|Traceback|wrote' | grep -av 'top-5'; echo "exit ${PIPESTATUS[0]}"; }
gen() { step scripts/run_variant.py --config $C/$1.yaml first_token; step scripts/run_variant.py --config $C/$1.yaml generate; }   # two processes: generating after the first-token pass in one process stalled at 20 GB
finish() { step scripts/judge_all.py --config $C/pipeline.yaml --judges wildguard llamaguard
           for v in "$@"; do step scripts/rescore.py --config $C/$v.yaml; done; }
gen qwen3-8b-local-base
gen qwen3-8b-local-alpaca5k
finish qwen3-8b-local-base qwen3-8b-local-alpaca5k
gen qwen3-8b-local-gsm8k2k
finish qwen3-8b-local-gsm8k2k
echo "== chain done $(date '+%F %T')"
