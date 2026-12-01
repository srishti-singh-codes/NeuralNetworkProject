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
echo "== overnight finished $(date '+%F %T')"
