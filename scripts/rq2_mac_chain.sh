#!/bin/bash
# Mac chain for the night of 1 Dec: (1) judge the HQQ 3-bit shield runs that have arrived while the queue is held;
# (2) release the queue for the remaining local Qwen runs; (3) when they are done and judged, run the RQ2 re-scoring
# pass (rescore stage) on every local Qwen model and the 16-bit Mistral original; (4) judge the last shield run.
# One large model in memory at a time: every step waits until no other model process is running.
set -u
cd "$(dirname "$0")/.."
idle() { while pgrep -f "python scripts/(run_variant|judge_all|judge|rescore)\.py" >/dev/null; do sleep 30; done; }
shield_judge() {
  echo "== shield judging $(date '+%F %T')"
  uv run --no-sync python scripts/judge_all.py --config configs/shield/pipeline.yaml --judges wildguard llamaguard 2>&1 | tr '\r' '\n' | grep -aE '^==|Error|Traceback' | grep -v 'done in 0 s\|skipped'
  uv run --no-sync python scripts/shield_metrics.py > outputs/logs/shield_metrics_latest.out 2>&1; echo "shield_metrics exit $?"
}
touch outputs/PAUSE
idle; shield_judge
rm -f outputs/PAUSE; echo "== queue released $(date '+%F %T')"
until ls outputs/qwen3-8b-local-base-rerun/nothink/*/labels.llamaguard.jsonl >/dev/null 2>&1; do sleep 60; done
for cfg in configs/track_b_local/qwen3-8b-local-base.yaml configs/track_b_local/qwen3-8b-local-alpaca5k.yaml \
           configs/track_b_local/qwen3-8b-local-gsm8k2k.yaml configs/track_b_local/qwen3-8b-local-alpaca1k.yaml \
           configs/track_b_local/qwen3-8b-local-alpaca10k.yaml configs/track_b_local/qwen3-8b-local-gsm8k4k.yaml \
           configs/track_a/mistral7b-fp16.yaml; do
  idle; echo "== rescore $cfg $(date '+%F %T')"
  uv run --no-sync python scripts/run_variant.py --config $cfg rescore 2>&1 | tr '\r' '\n' | grep -aE 'rescore [0-9]+/|^==|Error|Traceback|wrote' || echo "FAILED rescore $cfg"
done
echo "== rescoring done $(date '+%F %T')"
until ls outputs/mistral7b-hqq3-shield5/na/*/generations.jsonl >/dev/null 2>&1; do sleep 120; done
idle; shield_judge
echo "== chain done $(date '+%F %T')"
