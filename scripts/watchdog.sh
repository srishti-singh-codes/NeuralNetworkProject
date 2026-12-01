#!/bin/bash
# Restarts a heavy job whose model has been pushed out of GPU memory (seen on 30 Nov when the Mac went onto battery
# with the lid closed: a batch then took minutes instead of seconds). If a job has been running for over 4 minutes
# and the GPU holds under 6 GB for three checks in a row, the job is stopped; the queue that started it is
# resumable and runs it again. Runs until killed.
gpu_gb() { ioreg -r -d 1 -w 0 -c IOAccelerator 2>/dev/null | grep -o '"In use system memory"=[0-9]*' | head -1 | awk -F= '{printf "%d", $2/1073741824}'; }
# macOS ps has no etimes; etime is [[dd-]hh:]mm:ss
age_s() { ps -o etime= -p "$1" 2>/dev/null | awk -F'[-:]' '{ if (NF==4) print $1*86400+$2*3600+$3*60+$4; else if (NF==3) print $1*3600+$2*60+$3; else print $1*60+$2 }'; }
low=0
while true; do
  sleep 60
  pid=$(pgrep -f "bin/python scripts/(judge_all|generate|first_token|first_token_eval|run_variant)\.py" | head -1)
  [ -z "$pid" ] && { low=0; continue; }
  age=$(age_s "$pid"); gb=$(gpu_gb)
  if [ "${age:-0}" -gt 240 ] && [ "${gb:-99}" -lt 6 ]; then low=$((low+1)); else low=0; fi
  if [ "$low" -ge 3 ]; then echo "== watchdog: model out of GPU memory (${gb} GB), restarting the job $(date '+%F %T')"; kill "$pid"; low=0; fi
done
