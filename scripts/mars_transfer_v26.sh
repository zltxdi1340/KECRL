#!/bin/bash
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
export MP=$T/mpy/bin/python PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
for method in run repeat; do
 "$MP" -m experiments.mars_transfer_v26 jobs "$@" | xargs -P 26 -n 3 "$MP" -m experiments.mars_transfer_v26 "$method"
done
