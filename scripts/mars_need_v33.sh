#!/bin/bash
# Replay the open diagnostic only, without publishing results.
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
# Re-evaluate all three diagnostic panels and compare all archived transitions.
"$MP" -m experiments.mars_need_v33
"$MP" -m experiments.qualified_mars_need_v33
"$MP" -m experiments.rollout_mars_need_v33
"$MP" -m experiments.check_mars_need_v33
