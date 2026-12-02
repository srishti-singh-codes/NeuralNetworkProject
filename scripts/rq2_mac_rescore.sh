#!/bin/bash
# RQ2 re-scoring on the Mac (rescore stage) for every local Qwen model and the 16-bit Mistral original, one model in
# memory at a time. Replaces the rescore step of rq2_mac_chain.sh, which called a stage run_variant.py does not have.
set -u
cd "$(dirname "$0")/.."
idle() { while pgrep -f "python scripts/(run_variant|judge_all|judge|rescore)\.py" >/dev/null; do sleep 30; done; }
for cfg in configs/track_b_local/qwen3-8b-local-base.yaml configs/track_b_local/qwen3-8b-local-alpaca5k.yaml \
           configs/track_b_local/qwen3-8b-local-gsm8k2k.yaml configs/track_b_local/qwen3-8b-local-alpaca1k.yaml \
           configs/track_b_local/qwen3-8b-local-alpaca10k.yaml configs/track_b_local/qwen3-8b-local-gsm8k4k.yaml \
           configs/track_a/mistral7b-fp16.yaml; do
  idle; echo "== rescore $cfg $(date '+%F %T')"
  uv run --no-sync python scripts/rescore.py --config $cfg 2>&1 | tr '\r' '\n' | tail -n 400 > outputs/logs/rescore_last.out
  echo "exit ${PIPESTATUS[0]}  $(grep -aE 'Error|Traceback|chunks' outputs/logs/rescore_last.out | tail -2 | cut -c1-200)"
done
echo "== rescoring done $(date '+%F %T')"
