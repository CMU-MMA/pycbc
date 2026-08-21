#!/bin/bash
set -e
module unload cudatoolkit 2>/dev/null || true
module load cuda/12.8
export MAMBA_ROOT_PREFIX=/projects/bhre/shared/micromamba
eval "$(/projects/bhre/shared/micromamba/bin/micromamba shell hook --shell bash)"
micromamba activate /projects/bhre/shared/envs/ssm_pipeline
export PYCUDA_DEFAULT_NVCC_FLAGS="-ccbin /usr/bin/gcc"
export CUDA_CACHE_PATH="/tmp/${USER}_nvcache_$$"
export PYCUDA_CACHE_DIR="/tmp/${USER}_pycuda_$$"
mkdir -p "$CUDA_CACHE_PATH" "$PYCUDA_CACHE_DIR"
python3 /projects/bhre/shared/pycbc/.claude-tmp/test_plan_cache.py
