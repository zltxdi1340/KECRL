#!/usr/bin/env bash
set -euo pipefail
v5_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
v5_runtime="$v5_root/third_party/alfworld-v5-20261216"
[[ $v5_root == /home/zl202621/kecrl_ssd/KECRL && ! -L $v5_root/third_party && ! -L $v5_runtime ]]
[[ -d $v5_runtime/scratch && ! -L $v5_runtime/scratch && ! -L $v5_runtime/.venv ]]
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$v5_root"
export ALFWORLD_DATA="$v5_runtime" TMPDIR="$v5_runtime/scratch" TMP="$v5_runtime/scratch" TEMP="$v5_runtime/scratch"
export XDG_CACHE_HOME="$v5_runtime/scratch" TORCH_HOME="$v5_runtime/scratch"
cd -- "$v5_root"
exec "$v5_runtime/.venv/bin/python" "$@"
