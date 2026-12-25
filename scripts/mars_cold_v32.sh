#!/bin/bash
# Default is a read-only audit. Use run for a fresh study and replay for simulation.
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
ROOT=results/mars-cold-v32-20261225
case "${1:-check}" in
 run|replay)
    if [[ "$1" == replay ]]; then
      for stage in pilot open; do
        test -f "$ROOT/$stage/gate.json"
        for path in $("$MP" -c 'import json,sys; print(*[str(r["i"])+"-"+r["arm"]+".gz" for r in json.load(open(sys.argv[1]))["rows"]])' "$ROOT/$stage/gate.json"); do
          test -f "$ROOT/$stage/$path"
        done
      done
      test -f "$ROOT/open/audit.json"
    fi
    "$MP" -m experiments.mars_cold_v32 pilot
    "$MP" -m experiments.check_mars_cold_v32 pilot
    "$MP" -m experiments.mars_cold_v32 open
    if [[ "$1" == run ]]; then
        "$MP" -m experiments.check_mars_cold_v32 open publish
    fi
    ;;
 check) "$MP" -m experiments.check_mars_cold_v32 pilot ;;
 *) echo 'Usage: mars_cold_v32.sh [check|run|replay]' >&2; exit 2 ;;
esac
"$MP" -m experiments.check_mars_cold_v32 open
if [[ "${1:-check}" == run ]]; then
    "$MP" -m experiments.trace_mars_cold_v32 publish
else
    "$MP" -m experiments.trace_mars_cold_v32
fi
