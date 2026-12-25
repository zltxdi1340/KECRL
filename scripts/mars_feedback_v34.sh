#!/bin/bash
# Verify saved observation streams. replay also reruns native simulation.
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
case "${1:-check}" in
  check) ;;
  replay|run)
    flags=()
    if [[ "$1" == run ]]; then flags=(publish); fi
    for stage in preflight open; do
      "$MP" -m experiments.mars_feedback_v34 "$stage" "${flags[@]}"
      "$MP" -m experiments.check_mars_feedback_v34 "$stage" "${flags[@]}"
    done
    ;;
  *) echo "Usage: mars_feedback_v34.sh [check|replay|run]" >&2; exit 2 ;;
esac
if [[ "${1:-check}" == check ]]; then
  for stage in preflight open; do
    "$MP" -m experiments.check_mars_feedback_v34 "$stage"
  done
fi
"$MP" -m experiments.trace_mars_feedback_v34
