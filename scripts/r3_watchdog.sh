#!/bin/bash
# Round-three watchdog. Runs beside scripts/r3_queue.sh and needs nobody watching. If the queue log has had no new
# line for LIMIT seconds while an evaluation or training process is running, that process is frozen in swap (19 Dec):
# it is stopped, and the step's own second attempt (scripts/r3_step.sh) starts in a fresh process. It stops only
# python processes started from this repo's run_variant.py or local_finetune.py, never the queue. Ends with the queue.
#     nohup bash scripts/r3_watchdog.sh > /dev/null 2>&1 &
cd "$(dirname "$0")/.." || exit 1
L=outputs/logs/r3_queue.log; W=outputs/logs/r3_watchdog.log; LIMIT=${1:-1500}
echo "$(date '+%F %T') watchdog started, limit $LIMIT s" >> "$W"
while pgrep -f "scripts/r3_queue.sh" > /dev/null; do
  sleep 60
  [ -f "$L" ] || continue
  quiet=$(( $(date +%s) - $(stat -f %m "$L") ))
  [ "$quiet" -gt "$LIMIT" ] || continue
  pid=$(pgrep -f "\.venv/bin/python scripts/(run_variant|local_finetune)\.py" | head -1)
  [ -n "$pid" ] || continue
  echo "$(date '+%F %T') log quiet for $quiet s; stopping $pid: $(ps -o command= -p "$pid" | cut -c1-160)" >> "$W"
  echo "== watchdog $(date '+%F %T'): no log line for $quiet s, stopped process $pid" >> "$L"
  kill "$pid"
done
echo "$(date '+%F %T') queue ended, watchdog exits" >> "$W"
