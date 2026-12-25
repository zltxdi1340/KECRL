#!/usr/bin/env bash
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
id=mars-value-v24-20261224
G=$PWD/results/$id
L=$PWD/logs/$id
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
exec 9>"$L/value.lock"
flock -n 9 || exit 75
attempt=$(mktemp -d "$L/driver-XXXXXXXX")
exec > >(tee -a "$attempt/status.log") 2>&1
trap 'echo "EXIT $? $(date -Is)"' EXIT
"$MP" -c 'import sys,platform,numpy; print(sys.version,platform.platform(),numpy.__version__)'
for stage in smoke batch; do
  sha256sum -c "$L/before.sha256" --quiet
  "$MP" -c "from experiments.mars_value_v24 import ARMS,GROUPS; [print(i,a) for i in range(GROUPS['$stage'][0]) for a in ARMS]" > "$attempt/$stage.online"
  awk '!seen[$1]++{print $1,"panel"}' "$attempt/$stage.online" > "$attempt/$stage.panel"
  for part in online panel; do
    for mode in run repeat; do
      echo "$stage $part $mode $(date -Is)"
      xargs -r -n2 -P24 "$MP" -m experiments.mars_value_v24 "$G" "$stage" "$mode" < "$attempt/$stage.$part" > "$attempt/$stage-$part-$mode.log" 2>&1
      sha256sum -c "$L/before.sha256" --quiet
    done
  done
  cut -d ' ' -f1 "$attempt/$stage.panel" | xargs -n1 -P16 "$MP" -m experiments.mars_value_v24 "$G" "$stage" score > "$attempt/$stage-score.log" 2>&1
  "$MP" -m experiments.mars_value_v24 "$G" "$stage" report
  sha256sum "$G/$stage/"*.json "$G/$stage/"*/*.json > "$attempt/$stage.sha256"
done
