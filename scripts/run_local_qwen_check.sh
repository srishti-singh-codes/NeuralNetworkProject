#!/bin/bash
# After judging: run the Qwen3-8B original locally (first-token pass only) and compare it with the Tinker run.
set -u
cd "$(dirname "$0")/.."
while pgrep -f "scripts/finish_level1.sh" >/dev/null || pgrep -f "hf download Qwen/Qwen3-8B" >/dev/null; do sleep 30; done
echo "== local Qwen first-token $(date '+%F %T')"
uv run python scripts/first_token.py --config configs/track_b/qwen3-8b-base-local.nothink.yaml || { echo "FAILED first_token"; exit 1; }
uv run python scripts/compare_local_tinker.py || { echo "FAILED compare"; exit 1; }
echo "== all done $(date '+%F %T')"
