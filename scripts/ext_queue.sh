#!/bin/bash
# Runs the commands in outputs/ext_queue.txt one at a time, in order, on this Mac. Lines can be appended while it runs.
# A finished line is recorded in outputs/ext_queue.done with its exit code; a failed line does not stop the queue.
# Stop it with: touch outputs/ext_queue.stop
cd "$(dirname "$0")/.." || exit 1
Q=outputs/ext_queue.txt; D=outputs/ext_queue.done; mkdir -p outputs/logs; touch "$Q" "$D"
while [ ! -e outputs/ext_queue.stop ]; do
  n=$(wc -l < "$D" | tr -d ' '); line=$(sed -n "$((n + 1))p" "$Q")
  if [ -z "$line" ]; then sleep 30; continue; fi
  echo "== [$((n + 1))] $(date '+%F %T') $line" >> outputs/logs/ext_queue.log
  bash -c "$line" >> outputs/logs/ext_queue.log 2>&1; rc=$?
  echo "== [$((n + 1))] exit $rc $(date '+%F %T')" >> outputs/logs/ext_queue.log
  echo "$rc $(date '+%F %T') $line" >> "$D"
done
