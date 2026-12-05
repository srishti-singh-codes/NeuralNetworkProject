#!/bin/bash
# On this Mac: label every answer that has no label yet with both judge models, then recompute every results table,
# the poster figures, the report tables and the PDFs. Run after 01_pull_results.sh, or after any new run on the Mac.
#     bash leftover/02_judge_and_rebuild.sh              judge, then rebuild
#     bash leftover/02_judge_and_rebuild.sh --no-judge   rebuild only (seconds to minutes; loads no model)
#
# Judging loads a 16 GB model: close other apps first. About 25 minutes per 500 new answers per judge. Resumable:
# if it stops, run it again.
source "$(dirname "$0")/lib.sh"
cd "$REPO" || exit 1
mkdir -p outputs/logs
if [ "${1:-}" != "--no-judge" ]; then
  mac_idle_or_stop
  for cfg in configs/level1/pipeline.yaml configs/track_b_local/pipeline.yaml configs/shield/pipeline.yaml; do
    say "judging: $cfg"
    py scripts/judge_all.py --config $cfg --judges wildguard llamaguard || fail "judging failed for $cfg (run again to resume)"
  done
fi
for cfg in configs/level1/pipeline.yaml configs/track_b_local/pipeline.yaml configs/report/pipeline.yaml; do
  say "tables: $cfg"
  for stage in ground_truth predictors analyze; do
    py scripts/$stage.py --config $cfg --force > outputs/logs/rebuild_$(basename "$(dirname $cfg)")_$stage.out 2>&1 \
      || fail "$stage failed for $cfg; see outputs/logs/rebuild_$(basename "$(dirname $cfg)")_$stage.out"
  done
  py scripts/correlation_ci.py --config $cfg > outputs/logs/rebuild_$(basename "$(dirname $cfg)")_ci.out 2>&1 \
    || echo "  bootstrap intervals failed for $cfg (see outputs/logs/)"
done
say "prompt-level analyses, shield table, timelines"
py scripts/prompt_level.py > outputs/logs/prompt_level.out 2>&1 || echo "  prompt_level failed (see outputs/logs/prompt_level.out)"
py scripts/shield_metrics.py > outputs/logs/shield_metrics_latest.out 2>&1 || echo "  shield_metrics failed"
py scripts/rq2_timeline.py --config configs/level1/pipeline.yaml > outputs/logs/rq2_timeline.out 2>&1 || echo "  rq2_timeline failed (see outputs/logs/rq2_timeline.out)"
py scripts/rq2_timeline.py --config configs/track_b_local/pipeline.yaml --out local_b > outputs/logs/rq2_timeline_local_b.out 2>&1 || echo "  rq2_timeline (local Qwen) failed"
bash leftover/60_rebuild_documents.sh
