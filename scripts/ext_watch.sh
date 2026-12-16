#!/bin/bash
# Live view of the second-round queue (scripts/ext_queue.sh). Reads files only; starts and stops nothing.
#     bash scripts/ext_watch.sh [seconds between refreshes, default 10]
# Ctrl-C closes the view; the queue keeps running.
cd "$(dirname "$0")/.." || exit 1
Q=outputs/ext_queue.txt; D=outputs/ext_queue.done; L=outputs/logs/ext_queue.log; every=${1:-10}
short() { sed -E 's#bash scripts/ext_step.sh ##; s#configs/(track_a|track_b_local|ext)/##g; s# --data .*##; s# data/finetune.*##' | cut -c1-70; }
while true; do
  total=$(wc -l < "$Q" | tr -d ' '); n=$(wc -l < "$D" | tr -d ' '); cur=$((n + 1))
  clear
  echo "Second-round queue        $(date '+%a %d %b %H:%M:%S')"
  echo "------------------------------------------------------------------------"
  if pgrep -f "scripts/ext_queue.sh" > /dev/null; then state="running"; else state="NOT RUNNING (restart: nohup caffeinate -i -s bash scripts/ext_queue.sh &)"; fi
  echo "Queue: $state        finished $n of $total steps"
  printf "Power: %s   " "$(pmset -g batt | tail -1 | awk -F'\t' '{print $2}' | cut -d';' -f1-2)"
  echo "Swap used: $(sysctl -n vm.swapusage | awk '{print $6}')"
  echo
  echo "Done (exit code, finished at):"
  awk '{print "  " $1 "  " $3}' "$D" | paste -d' ' - <(sed -E 's/^[0-9]+ [0-9-]+ [0-9:]+ //; s/ \(run finished.*//' "$D" | short) | tail -8
  echo
  if [ "$cur" -le "$total" ]; then
    echo "Now, step $cur: $(sed -n "${cur}p" "$Q" | short)"
    started=$(grep -a "^== \[$cur\] " "$L" | tail -1 | awk '{print $4}')
    echo "  started $started"
    echo "  $(tail -c 40000 "$L" | LC_ALL=C tr '\r' '\n' | LC_ALL=C grep -a -E 'batches|chunks|^step |^== |loaded on|saved|failed|Traceback|Error' | tail -1 | cut -c1-110)"
    echo
    echo "Next:"
    sed -n "$((cur + 1)),$((cur + 5))p" "$Q" | short | sed 's/^/  /'
  else
    echo "All $total steps are done."
  fi
  echo
  echo "Tables: results/ext/   Log: $L   (Ctrl-C closes this view only)"
  sleep "$every"
done
