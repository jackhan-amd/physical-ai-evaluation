#!/usr/bin/env bash
set -euo pipefail
r="$1"; project="$2"; base="$3"
export ROCR_VISIBLE_DEVICES="${GPU_VISIBLE_DEVICES:-0}" HIP_VISIBLE_DEVICES=0 CUDA_VISIBLE_DEVICES=0
export PATH="$base/envs/base/bin:$PATH" OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TORCH_HOME="$r/models/torch-cache" HF_HOME="$r/models/huggingface" MPLBACKEND=Agg
export LD_LIBRARY_PATH="$base/compat:${LD_LIBRARY_PATH:-}"
python "$project/recipes/driving/mile-rssm/evaluation/mile_native_loop.py" --work-root "$r" --project "$project"
