#!/bin/bash
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
ROOT=results/kecrl-icml-final-v29-20261224
date
if [[ ! -e "$ROOT/lock.json" ]]; then
 "$MP" -m experiments.icml_final_v29 freeze
fi
for role in donor target panel; do
 if [[ "$role" == panel ]]; then "$MP" -m experiments.check_icml_final_v29; fi
 "$MP" -m experiments.icml_final_v29 "$role"
 date
done
"$MP" -m experiments.stats_icml_final_v29
date
echo COMPLETE
