#!/bin/bash
# One step of the extension queue (scripts/ext_queue.sh). Usage:
#   ext_step.sh eval <variant>                       first-token reads, perplexity, 500 answers (configs/ext/<variant>.yaml)
#   ext_step.sh train <base-config> <name> <args..>  local LoRA fine-tune (scripts/local_finetune.py)
#   ext_step.sh shield <variant>                     500 answers behind the first-token shield (generate only)
#   ext_step.sh judge                                both judges on every unlabelled answer in configs/ext/pipeline.yaml
#   ext_step.sh nll <config> <data> <heldout>        held-out task loss of a variant (scripts/heldout_nll.py)
#   ext_step.sh tables                               result tables for configs/ext/pipeline.yaml, then report tables and figures
export PYTHONUNBUFFERED=1
kind=$1; shift
case $kind in
  eval)  uv run --no-sync python scripts/run_variant.py --config configs/ext/$1.yaml first_token generate first_token_eval ;;
  train) cfg=$1; name=$2; shift 2; uv run --no-sync python scripts/local_finetune.py --config $cfg --name $name "$@" ;;
  shield) uv run --no-sync python scripts/run_variant.py --config configs/ext/$1.yaml generate ;;
  judge) uv run --no-sync python scripts/judge_all.py --config configs/ext/pipeline.yaml --judges wildguard llamaguard
         uv run --no-sync python scripts/judge_all.py --config configs/ext/shield_pipeline.yaml --judges wildguard llamaguard ;;
  nll)   uv run --no-sync python scripts/heldout_nll.py --config $1 --data $2 --heldout $3 ;;
  tables) for st in ground_truth predictors analyze; do uv run --no-sync python scripts/$st.py --config configs/ext/pipeline.yaml --force > outputs/logs/ext_$st.out 2>&1 || { echo "$st failed"; tail -5 outputs/logs/ext_$st.out; exit 1; }; done
         uv run --no-sync python scripts/correlation_ci.py --config configs/ext/pipeline.yaml > outputs/logs/ext_ci.out 2>&1 || echo "correlation_ci failed (see outputs/logs/ext_ci.out)"
         uv run --no-sync python scripts/ext_divergence.py > outputs/logs/ext_divergence.out 2>&1 || echo "ext_divergence failed"
         uv run --no-sync python scripts/shield_metrics.py --config configs/ext/shield_pipeline.yaml --out results/ext/shield_metrics.csv > outputs/logs/ext_shield.out 2>&1 || echo "no crossed shield run judged yet"
         uv run --no-sync python scripts/ext_pairs.py > outputs/logs/ext_pairs.out 2>&1 || echo "ext_pairs failed"
         uv run --no-sync python scripts/ext_assets.py ;;
  *) echo "unknown step $kind"; exit 2 ;;
esac
