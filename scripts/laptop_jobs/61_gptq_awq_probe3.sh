#!/bin/bash
# Third probe for GPTQ and AWQ: install the CUDA compiler into ~/venv_gptq only (PyPI package nvidia-cuda-nvcc, same
# 13.2 series as the CUDA runtime that torch brought), then repeat probe 2 with CUDA_HOME set. No system package.
set -u
V=~/venv_gptq
uv pip install --python $V/bin/python "nvidia-cuda-nvcc==13.2.*" "nvidia-nvvm==13.2.*" "nvidia-cuda-crt==13.2.*" 2>&1 | tail -3
source scripts/laptop_jobs/gptq_env.sh
ls "$CUDA_HOME" 2>/dev/null | tr '\n' ' '; echo
bash scripts/laptop_jobs/60_gptq_awq_probe2.sh
