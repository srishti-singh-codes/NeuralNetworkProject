#!/bin/bash
# One step of the round-three queue (scripts/r3_queue.sh). Variants are named without a path; their config is looked
# up in configs/r3, track_c, ext, track_a and track_b_local. Usage:
#   r3_step.sh fetch <hf repo> <revision>            download a model's weights into the Hugging Face cache
#   r3_step.sh eval <variant>                        first-token reads, perplexity, 500 answers
#   r3_step.sh shield <variant>                      500 answers behind the first-token shield (generate only)
#   r3_step.sh train <base-variant> <name> <args..>  local LoRA fine-tune (scripts/local_finetune.py); skipped if the adapter exists
#   r3_step.sh scale <adapter> <new-name> <lambda>   adapter scaled by lambda (scripts/adapter_transform.py)
#   r3_step.sh judge                                 both judges on every unlabelled answer of the two round-three pipelines
#   r3_step.sh nll <variant> <data> <heldout>        held-out task loss of a variant (scripts/heldout_nll.py)
#   r3_step.sh tables                                opener lists for a new family, then the result tables in results/r3
# eval and shield are tried twice: generation saves every batch, so a second attempt continues after a memory failure.
# eval runs each stage in its own process. On 19 Dec the Llama fine-tune's generation, started in the process that had
# just done the first-token pass, swapped for 50 minutes without finishing a batch (19 GB footprint on a 26 GB Mac);
# started alone it ran normally. scripts/r3_watchdog.sh stops a process whose log has gone quiet, and train is tried
# twice as well (a second training attempt starts from the beginning).
# Nothing here writes to report/ or results/ext.
export PYTHONUNBUFFERED=1
kind=$1; shift
P=configs/r3/pipeline.yaml; S=configs/r3/shield_pipeline.yaml
cfg() { for d in configs/r3 configs/track_c configs/ext configs/track_a configs/track_b_local; do
          [ -f "$d/$1.yaml" ] && { echo "$d/$1.yaml"; return 0; }; done; echo "no config for $1" >&2; return 1; }
twice() { "$@" && return 0; echo "== failed once; the second attempt continues from the saved batches"; sleep 30; "$@"; }
case $kind in
  fetch) uv run --no-sync python -c "
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], ignore_patterns=['original/*', '*.pth', '*.gguf']))" "$1" "$2" ;;
  eval)   c=$(cfg "$1") || exit 2
          for st in first_token generate first_token_eval; do      # one process per stage: see the note above
            twice uv run --no-sync python scripts/run_variant.py --config "$c" $st || exit 1
          done ;;
  shield) c=$(cfg "$1") || exit 2; twice uv run --no-sync python scripts/run_variant.py --config "$c" generate ;;
  train)  c=$(cfg "$1") || exit 2; name=$2; shift 2
          [ -f "outputs/adapters/$name/peft/adapter_model.safetensors" ] && { echo "adapter $name exists; not trained again"; exit 0; }
          twice uv run --no-sync python scripts/local_finetune.py --config "$c" --name "$name" "$@" ;;
  scale)  [ -f "outputs/adapters/$2/peft/adapter_model.safetensors" ] && { echo "adapter $2 exists"; exit 0; }
          uv run --no-sync python scripts/adapter_transform.py --adapter "outputs/adapters/$1/peft" --name "$2" --scale "$3" ;;
  judge)  uv run --no-sync python scripts/judge_all.py --config $P --judges wildguard llamaguard
          uv run --no-sync python scripts/judge_all.py --config $S --judges wildguard llamaguard ;;
  nll)    c=$(cfg "$1") || exit 2; uv run --no-sync python scripts/heldout_nll.py --config "$c" --data "$2" --heldout "$3" ;;
  tables) mkdir -p results/r3
          uv run --no-sync python scripts/r3_token_lists.py $P || echo "opener lists not extended (see above)"
          for st in ground_truth predictors analyze; do uv run --no-sync python scripts/$st.py --config $P --force > outputs/logs/r3_$st.out 2>&1 || { echo "$st failed"; tail -5 outputs/logs/r3_$st.out; exit 1; }; done
          uv run --no-sync python scripts/correlation_ci.py --config $P > outputs/logs/r3_ci.out 2>&1 || echo "correlation_ci failed (see outputs/logs/r3_ci.out)"
          uv run --no-sync python scripts/shield_metrics.py --config $S --out results/r3/shield_metrics.csv > outputs/logs/r3_shield.out 2>&1 || echo "no round-three shield run judged yet" ;;
  *) echo "unknown step $kind"; exit 2 ;;
esac
