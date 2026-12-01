#!/bin/bash
# After the overnight runner: bring over what the NVIDIA laptop has generated, judge it here (the judges need more
# memory than the laptop has), and recompute the Level 1 metrics and the prompt-level analyses. Resumable.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "scripts/overnight.sh" >/dev/null; do sleep 30; done
echo "== pull laptop outputs $(date '+%F %T')"
rsync -a --rsync-path="wsl rsync" -e "$HOME/.local/bin/fta-wssh" --include 'mistral7b-*/***' --exclude '*' \
  asus@10.0.0.253:/home/tanush/NeuralNetworkProject/outputs/ outputs/ || echo "pull failed (laptop unreachable); using what is here"
echo "== judging $(date '+%F %T')"
uv run python scripts/judge_all.py --config configs/level1/pipeline.yaml --judges wildguard llamaguard || { echo "FAILED judging"; exit 1; }
for stage in ground_truth predictors analyze; do
  uv run python scripts/$stage.py --config configs/level1/pipeline.yaml --force || { echo "FAILED $stage"; exit 1; }
done
uv run python scripts/prompt_level.py > outputs/logs/prompt_level.out 2>&1 || echo "prompt_level failed (see outputs/logs/prompt_level.out)"
echo "== all done $(date '+%F %T')"
