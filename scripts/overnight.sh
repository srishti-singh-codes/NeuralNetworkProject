#!/bin/bash
# Runs the evening queue and then the shield queue, unattended. Both are resumable, so a failed or stalled pass is
# simply run again (up to 6 times each). A watchdog handles the stall seen on 30 Nov: when the Mac went onto battery
# with the lid closed, the loaded model was pushed out of GPU memory and a batch took minutes instead of seconds.
# scripts/watchdog.sh stops a job in that state and the loop below runs it again.
set -u
cd "$(dirname "$0")/.."
scripts/watchdog.sh &
WD=$!
trap 'kill $WD 2>/dev/null' EXIT
for q in run_evening_queue run_shield_queue; do
  for attempt in 1 2 3 4 5 6; do
    echo "== $q attempt $attempt $(date '+%F %T')"
    scripts/$q.sh > outputs/logs/$q.attempt$attempt.log 2>&1
    grep -q "== all done" outputs/logs/$q.attempt$attempt.log && break
    sleep 20
  done
done
# Last and optional: the local full-distribution read of Qwen3-8B, to compare with Tinker's top-1,000. In 16-bit the
# model is about 16 GB and loading it on the 26 GB Mac swaps heavily, so it gets one attempt and blocks nothing.
kill $WD 2>/dev/null
echo "== local qwen check $(date '+%F %T')"
{ uv run python scripts/first_token.py --config configs/track_b/qwen3-8b-base-local.nothink.yaml && uv run python scripts/compare_local_tinker.py; } > outputs/logs/local_qwen_check.log 2>&1 && echo "== local qwen check done" || echo "== local qwen check FAILED (optional step)"
echo "== overnight finished $(date '+%F %T')"
