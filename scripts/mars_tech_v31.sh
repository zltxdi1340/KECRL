#!/bin/bash
# Default is a read-only audit. Use run for a fresh study and replay for simulation.
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
ROOT=results/mars-tech-v31-20261225
case "${1:-check}" in
 run)
   if [[ ! -e "$ROOT/lab.json" ]]; then
     "$MP" -m experiments.mars_tech_v31
   fi
   if [[ ! -e "$ROOT/stream/rows.json" ]]; then
     "$MP" -m experiments.mars_tech_stream_v31
   fi
   if [[ ! -e "$ROOT/scoped/rows.json" ]]; then
     "$MP" -m experiments.mars_edge_v31
   fi
   if [[ ! -e "$ROOT/paths.json" ]]; then
     "$MP" -m experiments.audit_mars_tech_paths_v31
   fi
   ;;
 replay)
   "$MP" -m experiments.check_mars_tech_v31 --replay-lab
   "$MP" -m experiments.mars_tech_stream_v31
   "$MP" -m experiments.mars_edge_v31
   ;;
 check) ;;
 *) echo 'usage: scripts/mars_tech_v31.sh [check|run|replay]' >&2; exit 2 ;;
esac
"$MP" -m experiments.check_mars_tech_v31
"$MP" - <<'PY'
from experiments import audit_mars_tech_paths_v31 as paths
from experiments.check_mars_tech_v31 import same,OUT
same(OUT/"paths.json",paths.analyze())
print("OK paths")
PY
