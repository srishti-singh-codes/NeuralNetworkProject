#!/bin/bash
# To-do 4 (done on 5 Dec): were the fine-tuning examples rendered with a thinking block? Loads no model; 1 minute.
#     bash leftover/40_training_template_check.sh
# Writes results/sanity/training_template.csv. Result on 5 Dec: every example of every run has an EMPTY thinking
# block before the answer, which is the format the fine-tune reproduces when thinking is switched on.
source "$(dirname "$0")/lib.sh"
HF_HUB_OFFLINE=1 py scripts/check_training_template.py 2>&1 | grep -v "^WARNING"
