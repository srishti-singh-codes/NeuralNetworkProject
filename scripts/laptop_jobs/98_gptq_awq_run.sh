#!/bin/bash
# Full run of the two pre-built 4-bit checkpoints (GPTQ, AWQ) once the probe (60_gptq_awq_probe2.sh) prints PROBE OK.
# Answers to the 500 evaluation prompts, the first-token reads, perplexity, and the RQ2 re-scoring pass. They use
# their own Python environment (~/venv_gptq) because gptqmodel pins an older transformers. Judged on the Mac.
export FTA_PY=~/venv_gptq/bin/python
source scripts/laptop_jobs/gptq_env.sh
for v in gptq4 awq4; do
  bash scripts/laptop_jobs/stages.sh configs/track_a/mistral7b-$v.yaml generate first_token_eval first_token rescore \
    || echo "FAILED $v (continuing with the next one)"
done
