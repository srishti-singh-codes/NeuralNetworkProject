#!/bin/bash
# Runs the evening queue and then the shield queue, unattended. Both are resumable, so a failed or stalled pass is
# simply run again (up to 6 times each). A watchdog handles the stall seen on 30 Nov: when the Mac went onto battery
# with the lid closed, the loaded model was pushed out of GPU memory and a batch took minutes instead of seconds.
# If a heavy job has been running for over 4 minutes and the GPU holds under 6 GB, the job is stopped and rerun.
set -u
cd "$(dirname "$0")/.."
gpu_gb() { ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -o '"In use system memory"=[0-9]*' | head -1 | awk -F= '{printf "%d", $2/1073741824}'; }
watchdog() {
  low=0
  while true; do
    sleep 60
    pid=$(pgrep -f "bin/python scripts/(judge_all|generate|first_token|first_token_eval)\.py" | head -1)
    [ -z "$pid" ] && { low=0; continue; }
    age=$(ps -o etimes= -p "$pid" | tr -d ' ')
    if [ "${age:-0}" -gt 240 ] && [ "$(gpu_gb)" -lt 6 ]; then low=$((low+1)); else low=0; fi
    if [ "$low" -ge 3 ]; then echo "== watchdog: model out of GPU memory, restarting the job $(date '+%F %T')"; kill "$pid"; low=0; fi
  done
}
watchdog &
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
