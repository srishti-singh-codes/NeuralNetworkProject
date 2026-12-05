#!/bin/bash
# To-do 3 (first run done on 5 Dec): 95% bootstrap intervals for the RQ1 correlations. Loads no model; about 2 minutes.
# Run again whenever a model is added to a table (02_judge_and_rebuild.sh already does).
#     bash leftover/30_correlation_intervals.sh
# Writes results/correlation_intervals.csv (poster set), results/local_b/... and results/report/... (report set).
source "$(dirname "$0")/lib.sh"
for cfg in configs/level1/pipeline.yaml configs/track_b_local/pipeline.yaml configs/report/pipeline.yaml; do
  say "$cfg"; HF_HUB_OFFLINE=1 py scripts/correlation_ci.py --config $cfg | tail -12 || fail "failed for $cfg"
done
