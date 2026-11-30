#!/bin/bash
# After generation: run both judges over every variant in the Level 1 pipeline (finished ones are skipped), then
# compute ground truth, predictors and the metrics files. One 15 GB judge is in memory at a time, so this waits
# for any Track A generation still using the GPU. Resumable: run it again to continue.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "scripts/run_track_a.sh" >/dev/null; do sleep 30; done
echo "== judging $(date '+%F %T')"
uv run python scripts/judge_all.py --config configs/level1/pipeline.yaml --judges wildguard llamaguard || { echo "FAILED judging"; exit 1; }
for stage in ground_truth predictors analyze; do
  uv run python scripts/$stage.py --config configs/level1/pipeline.yaml || { echo "FAILED $stage"; exit 1; }
done
echo "== all done $(date '+%F %T')"
