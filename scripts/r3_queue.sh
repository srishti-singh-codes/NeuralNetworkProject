#!/bin/bash
# Round three. Runs the commands in outputs/r3_queue.txt one at a time, in order, on this Mac. Lines can be appended while it runs.
# A finished line is recorded in outputs/r3_queue.done with its exit code; a failed line does not stop the queue.
# Stop it with: touch outputs/r3_queue.stop
cd "$(dirname "$0")/.." || exit 1
Q=outputs/r3_queue.txt; D=outputs/r3_queue.done; mkdir -p outputs/logs; touch "$Q" "$D"
while [ ! -e outputs/r3_queue.stop ]; do
  n=$(wc -l < "$D" | tr -d ' '); line=$(sed -n "$((n + 1))p" "$Q")
  if [ -z "$line" ]; then sleep 30; continue; fi
  echo "== [$((n + 1))] $(date '+%F %T') $line" >> outputs/logs/r3_queue.log
  bash -c "$line" >> outputs/logs/r3_queue.log 2>&1; rc=$?
  echo "== [$((n + 1))] exit $rc $(date '+%F %T')" >> outputs/logs/r3_queue.log
  echo "$rc $(date '+%F %T') $line" >> "$D"
done
