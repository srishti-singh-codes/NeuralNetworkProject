#!/bin/bash
# To-do 1: the two missing compression variants, 4-bit GPTQ and 4-bit AWQ Mistral-7B (the empty row in the poster's
# quantization table). They run on the NVIDIA laptop. Three steps; run them in this order.
#
#     bash leftover/10_gptq_awq.sh probe      1. does each checkpoint load and answer one harmless prompt? (about 10 min)
#     bash leftover/10_gptq_awq.sh compiler   2. only if the probe says the CUDA compiler is missing: install it (root, about 3 GB)
#     bash leftover/10_gptq_awq.sh run        3. only after "PROBE OK": the full run (about 3 to 5 hours), then copy back
#
# State on 2 Dec 2026: GPTQ with the plain PyTorch kernel ran out of the laptop's 8 GB; AWQ (and GPTQ's fast kernel)
# need the CUDA compiler (nvcc), which is not installed. Step 2 is the untested next thing to try. If the probe still
# fails after step 2, stop: record the cut in docs/DECISIONS.md and delete the empty table row (README, to-do 1).
source "$(dirname "$0")/lib.sh"
step="${1:-}"
case "$step" in
  probe)
    laptop_connect; laptop_ensure_runner; laptop_sync_code
    laptop_enqueue "$REPO/scripts/laptop_jobs/60_gptq_awq_probe2.sh"
    laptop_wait
    say "probe result (PROBE OK = it works; PROBE FAILED = read the reason)"
    laptop_bash <<EOF
grep -a "PROBE\|rejected" $LAPTOP_REPO/outputs/logs/60_gptq_awq_probe2.log | tail -12
EOF
    echo; echo "If a line mentions CUDA_HOME or nvcc: bash leftover/10_gptq_awq.sh compiler   then run the probe again."
    echo "If both say PROBE OK:                    bash leftover/10_gptq_awq.sh run"
    ;;
  compiler)
    echo "This installs Ubuntu's CUDA compiler package (nvidia-cuda-toolkit) system-wide inside the laptop's Ubuntu, as root."
    echo "It changes the laptop owner's machine: ask them first, and add it to the undo list (leftover/90_undo_system_changes.sh prints it)."
    ask "Install it now?" || exit 0
    laptop_connect
    f="$(mktemp -t fta_cuda).sh"
    cat > "$f" <<'EOF'
export DEBIAN_FRONTEND=noninteractive
apt-get update -q && apt-get install -y -q nvidia-cuda-toolkit && echo "INSTALLED: $(nvcc --version | tail -1)" || echo "INSTALL FAILED"
echo "nvcc is at: $(command -v nvcc)"
EOF
    laptop_script_root "$f" | tail -6; rm -f "$f"
    echo; echo "Now run the probe again: bash leftover/10_gptq_awq.sh probe"
    echo "If the probe then complains that CUDA_HOME is not set, add this line near the top of scripts/laptop_jobs/60_gptq_awq_probe2.sh"
    echo "and scripts/laptop_jobs/98_gptq_awq_run.sh:   export CUDA_HOME=/usr"
    ;;
  run)
    laptop_connect; laptop_ensure_runner; laptop_sync_code
    say "copying the original model's answers to the laptop (the re-scoring pass reads them)"
    laptop_rsync -a --include 'mistral7b-fp16/' --include 'mistral7b-fp16/na/' --include 'mistral7b-fp16/na/*/' \
      --include 'mistral7b-fp16/na/*/generations.jsonl' --exclude '*' "$REPO/outputs/" "$LAPTOP:$LAPTOP_REPO/outputs/"
    laptop_enqueue "$REPO/scripts/laptop_jobs/98_gptq_awq_run.sh"
    laptop_wait
    bash "$(dirname "$0")/01_pull_results.sh"
    echo; echo "Then, on this Mac: bash leftover/02_judge_and_rebuild.sh   (labels the 1,000 new answers and fills the table row)"
    ;;
  *) sed -n 2,13p "$0"; exit 1;;
esac
