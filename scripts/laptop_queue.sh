#!/bin/bash
# Job queue for the NVIDIA laptop (runs inside its Ubuntu/WSL2 side). Jobs are shell scripts dropped into
# ~/fta_jobs/queue/; they run one at a time in name order, each logging to outputs/logs/<job>.log, and move to
# ~/fta_jobs/done/ or ~/fta_jobs/failed/. The runner keeps waiting for new jobs, so adding a file launches it as
# soon as the GPU is free. Every stage is resumable, so a failed job can be dropped back into queue/.
export PATH="$HOME/.local/bin:$PATH"; export HF_HUB_OFFLINE=1
Q=~/fta_jobs; mkdir -p $Q/queue $Q/done $Q/failed
cd ~/NeuralNetworkProject; mkdir -p outputs/logs
exec 9> $Q/runner.lock; flock -n 9 || { echo "runner already active"; exit 0; }
while true; do
  job=$(ls $Q/queue/*.sh 2>/dev/null | head -1)
  if [ -z "$job" ]; then echo "idle $(date '+%F %T')" > $Q/state; sleep 20; continue; fi
  name=$(basename "$job" .sh)
  echo "running $name $(date '+%F %T')" > $Q/state
  { echo "== start $(date '+%F %T')"; bash "$job" && echo "== all done $(date '+%F %T')" || echo "FAILED $name $(date '+%F %T')"; } >> outputs/logs/$name.log 2>&1
  if tail -1 outputs/logs/$name.log | grep -q "== all done"; then mv "$job" $Q/done/; else mv "$job" $Q/failed/; fi
  echo "$(date '+%F %T') finished $name" >> $Q/history
done
