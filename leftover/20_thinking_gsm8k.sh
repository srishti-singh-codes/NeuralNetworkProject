#!/bin/bash
# To-do 2: the third thinking-on model, Qwen3-8B fine-tuned on GSM8K 2k (paused on 2 Dec). Runs on this Mac only:
# 16-bit Qwen3-8B plus the downloaded adapter in outputs/adapters/qwen3-8b-gsm8k2k-v2/. One model in memory at a time.
#     bash leftover/20_thinking_gsm8k.sh
# Steps: first-token pass, answers with thinking on (500 prompts), both judges, re-scoring, the thinking-on tables.
# Time: not measured for this model. The original took most of a day (it thinks for about 480 tokens per prompt);
# Alpaca 5k was much faster (it thinks for 1 token). Close other apps; every step resumes if you run the script again.
source "$(dirname "$0")/lib.sh"
cd "$REPO" || exit 1
C=configs/track_b_local_think; V=qwen3-8b-local-gsm8k2k
ls outputs/adapters/qwen3-8b-gsm8k2k*/peft/adapter_config.json >/dev/null 2>&1 || fail "the GSM8K 2k adapter is not in outputs/adapters/ on this Mac"
mac_idle_or_stop
export FTA_GEN_SUBBATCH=4    # decode each saved batch of 8 in two pieces of 4; a full 8 pushed the Mac into swap on 2 Dec
say "1/5 first-token pass";            py scripts/run_variant.py --config $C/$V.yaml first_token || fail "first_token failed"
say "2/5 answers with thinking on";    py scripts/run_variant.py --config $C/$V.yaml generate    || fail "generate failed (run again to resume)"
say "3/5 judging";                     py scripts/judge_all.py --config $C/pipeline.yaml --judges wildguard llamaguard || fail "judging failed"
say "4/5 re-scoring";                  py scripts/rescore.py --config $C/$V.yaml || fail "rescore failed"
say "5/5 tables"
py scripts/ground_truth.py --config $C/pipeline.yaml --force || fail "ground_truth failed"
cp outputs/_local_b_think/_parts/ground_truth.csv results/local_b_think/ground_truth_think.csv
py scripts/rq2_timeline_think.py --config $C/pipeline.yaml --out local_b_think || fail "thinking-on timeline failed"
echo; echo "Done. New rows are in results/local_b_think/. Then: bash leftover/60_rebuild_documents.sh"
