#!/bin/bash
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
case "${1:-check}" in
    run|replay|check) for stage in preflight open; do
        "$MP" -m experiments.mars_worlds_v37 "$stage" "${1:-check}"
        "$MP" -m experiments.mars_worlds_panel_v37 "$stage" "${1:-check}"
    done ;;
    *) exit 2 ;;
esac
