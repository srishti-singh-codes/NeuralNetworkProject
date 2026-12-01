#!/bin/bash
# The Mac's queue after the shield runs. Each round: (1) pull what the NVIDIA laptop has generated; (2) judge it and
# recompute the Level 1 tables, prompt-level analyses, shield table and poster figures; (3) judge and summarise the
# local Qwen runs; (4) generate ONE more local Qwen run (16-bit base model plus a downloaded adapter), if any is left.
# It ends when no local run is left and the laptop's queue is empty. One large model in memory at a time. Resumable.
set -u
cd "$(dirname "$0")/.."
W="$HOME/.local/bin/fta-wssh"
LOCAL="base alpaca5k gsm8k2k alpaca1k alpaca10k gsm8k4k base-rerun"
done_local() { ls outputs/qwen3-8b-local-$1/nothink/*/first_token_eval_full.npz >/dev/null 2>&1; }
while pgrep -f "^(/bin/)?bash scripts/(overnight|run_shield_queue)\.sh" >/dev/null; do sleep 30; done
for round in $(seq 1 60); do
  echo "== round $round: pull laptop outputs $(date '+%F %T')"
  rsync -a --rsync-path="wsl rsync" -e "$W" --exclude '_partial' --include 'mistral7b-*/***' --exclude '*' \
    asus@10.0.0.253:/home/tanush/NeuralNetworkProject/outputs/ outputs/ || echo "pull failed (laptop unreachable); using what is here"
  echo "== judging level 1 $(date '+%F %T')"
  uv run --no-sync python scripts/judge_all.py --config configs/level1/pipeline.yaml --judges wildguard llamaguard || { echo "FAILED judging"; exit 1; }
  for stage in ground_truth predictors analyze; do
    uv run --no-sync python scripts/$stage.py --config configs/level1/pipeline.yaml --force || { echo "FAILED $stage"; exit 1; }
  done
  uv run --no-sync python scripts/prompt_level.py > outputs/logs/prompt_level.out 2>&1 || echo "prompt_level failed (see outputs/logs/prompt_level.out)"
  uv run --no-sync python scripts/shield_metrics.py > outputs/logs/shield_metrics_latest.out 2>&1 || true
  uv run --no-sync python scripts/poster_figures.py > /dev/null 2>&1 || echo "poster figures failed"
  if done_local base; then
    echo "== judging local Qwen runs $(date '+%F %T')"
    uv run --no-sync python scripts/judge_all.py --config configs/track_b_local/pipeline.yaml --judges wildguard llamaguard || echo "local judging failed"
    uv run --no-sync python scripts/build_token_lists.py --config configs/track_b_local/pipeline.yaml > outputs/logs/token_lists_local.out 2>&1 || true
    for stage in ground_truth predictors analyze; do
      uv run --no-sync python scripts/$stage.py --config configs/track_b_local/pipeline.yaml --force > outputs/logs/local_b_$stage.out 2>&1 || echo "local $stage failed (see outputs/logs/local_b_$stage.out)"
    done
  fi
  next=""
  for v in $LOCAL; do
    done_local $v && continue
    case $v in base|base-rerun) ;; *) ls outputs/adapters/qwen3-8b-${v}*/peft/adapter_config.json >/dev/null 2>&1 || { echo "adapter for $v not downloaded; skipped"; continue; };; esac
    next=$v; break
  done
  if [ -n "$next" ]; then
    while [ -f outputs/PAUSE ]; do sleep 60; done   # touch outputs/PAUSE to hold before the next local Qwen run
    echo "== local Qwen run: $next $(date '+%F %T')"
    uv run --no-sync python scripts/run_variant.py --config configs/track_b_local/qwen3-8b-local-$next.yaml first_token generate first_token_eval \
      || echo "FAILED local run $next (will retry next round)"
    continue
  fi
  state=$("$W" asus@10.0.0.253 'wsl -e cat /home/tanush/fta_jobs/state; wsl -e ls /home/tanush/fta_jobs/queue' 2>/dev/null | tr -d '\000\r')
  echo "== laptop: $(echo "$state" | tr '\n' ' ')"
  case "$state" in idle*) [ "$(echo "$state" | wc -l | tr -d ' ')" -le 1 ] && break;; esac
  sleep 600
done
echo "== all done $(date '+%F %T')"
