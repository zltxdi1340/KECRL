#!/bin/bash
# Verify existing receipts only. Never starts an environment rollout.
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
case "${1:-all}" in
 dev|formal) "$T/mpy/bin/python" -m experiments.check_icml_v30 "$1" ;;
 all) for role in dev formal; do "$T/mpy/bin/python" -m experiments.check_icml_v30 "$role"; done ;;
 *) echo 'usage: scripts/icml_v30_check.sh [dev|formal|all]' >&2; exit 2 ;;
esac
