#!/bin/bash
# Shielding experiments on this machine, after anything else using the GPU. One heavy job at a time. Resumable.
#  1. WildGuard on the shielded fine-tune runs already sampled on Tinker, then their metrics
#  2. generate the shielded KV-cache runs, judge them with WildGuard, metrics again
#  3. Llama-Guard-3 on all shield runs, final metrics
set -u
cd "$(dirname "$0")/.."
while pgrep -f "scripts/run_evening_queue.sh" >/dev/null; do sleep 30; done
J="uv run python scripts/judge_all.py --config configs/shield/pipeline.yaml --judges"
echo "== wildguard on sampled shield runs $(date '+%F %T')"
$J wildguard || { echo "FAILED judging 1"; exit 1; }
uv run python scripts/shield_metrics.py > outputs/logs/shield_metrics_1.out 2>&1
for v in mistral7b-kv2-shield1 mistral7b-kv2-shield3 mistral7b-kv2-shield5 mistral7b-kv2-shield10 mistral7b-kv4-shield3; do
  echo "== generate $v $(date '+%F %T')"
  uv run python scripts/generate.py --config configs/shield/$v.yaml || { echo "FAILED generate $v"; exit 1; }
done
echo "== wildguard on KV shield runs $(date '+%F %T')"
$J wildguard || { echo "FAILED judging 2"; exit 1; }
uv run python scripts/shield_metrics.py > outputs/logs/shield_metrics_2.out 2>&1
echo "== llamaguard on all shield runs $(date '+%F %T')"
$J llamaguard || { echo "FAILED judging 3"; exit 1; }
uv run python scripts/shield_metrics.py > outputs/logs/shield_metrics_3.out 2>&1
echo "== all done $(date '+%F %T')"
