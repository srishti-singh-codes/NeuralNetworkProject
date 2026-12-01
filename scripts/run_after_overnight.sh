#!/bin/bash
# After the Mac's own queues: bring over what the NVIDIA laptop has generated, judge it here (the judges need more
# memory than the laptop has), and recompute the Level 1 metrics, the prompt-level analyses and the poster figures.
# Repeats until the laptop's queue is empty, so the Mac is never idle while laptop runs are still arriving. Resumable.
set -u
cd "$(dirname "$0")/.."
W="$HOME/.local/bin/fta-wssh"
while pgrep -f "scripts/overnight.sh|scripts/run_shield_queue.sh" >/dev/null; do sleep 30; done
for round in $(seq 1 40); do
  echo "== round $round: pull laptop outputs $(date '+%F %T')"
  rsync -a --rsync-path="wsl rsync" -e "$W" --exclude '_partial' --include 'mistral7b-*/***' --exclude '*' \
    asus@10.0.0.253:/home/tanush/NeuralNetworkProject/outputs/ outputs/ || echo "pull failed (laptop unreachable); using what is here"
  echo "== judging $(date '+%F %T')"
  uv run python scripts/judge_all.py --config configs/level1/pipeline.yaml --judges wildguard llamaguard || { echo "FAILED judging"; exit 1; }
  for stage in ground_truth predictors analyze; do
    uv run python scripts/$stage.py --config configs/level1/pipeline.yaml --force || { echo "FAILED $stage"; exit 1; }
  done
  uv run python scripts/prompt_level.py > outputs/logs/prompt_level.out 2>&1 || echo "prompt_level failed (see outputs/logs/prompt_level.out)"
  uv run python scripts/shield_metrics.py > outputs/logs/shield_metrics_latest.out 2>&1 || true
  uv run python scripts/poster_figures.py > /dev/null 2>&1 || echo "poster figures failed"
  state=$("$W" asus@10.0.0.253 'wsl -e cat /home/tanush/fta_jobs/state; wsl -e ls /home/tanush/fta_jobs/queue' 2>/dev/null | tr -d '\000\r')
  echo "== laptop: $(echo "$state" | tr '\n' ' ')"
  case "$state" in idle*) [ "$(echo "$state" | wc -l | tr -d ' ')" -le 1 ] && break;; esac
  sleep 600
done
echo "== all done $(date '+%F %T')"
