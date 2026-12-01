#!/bin/bash
# First-token read on the 500 evaluation prompts for the 4-bit NF4 Mistral (for the prompt-level analyses).
bash scripts/laptop_jobs/stages.sh configs/track_a/mistral7b-nf4.yaml first_token_eval
