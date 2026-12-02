#!/bin/bash
# RQ2: teacher-forced re-scoring at every answer position, on each quantized model's own answers and on the 16-bit
# original's answers (forced text). No generation. Needs outputs/mistral7b-fp16/na/*/generations.jsonl from the Mac.
for v in mistral7b-hqq3 mistral7b-nf4 mistral7b-hqq4 mistral7b-hqq2; do
  uv run python scripts/run_variant.py --config configs/track_a/$v.yaml rescore || echo "FAILED $v (continuing)"
done
