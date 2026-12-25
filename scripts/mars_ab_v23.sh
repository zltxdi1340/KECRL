#!/usr/bin/env bash
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
id=mars-ab-v23-20261223
G=$PWD/results/$id
L=$PWD/logs/$id
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
exec 9>"$L/driver.lock"
flock -n 9 || exit 75
sha256sum -c "$L/before.sha256" --quiet
sha256sum -c "$L/pilot.sha256" --quiet
"$MP" -c 'import json,sys;assert json.load(open(sys.argv[1]))["gate"]["pass"]' "$G/pilot/summary.json"
mkdir -p "$G/batch"
attempt=$(mktemp -d "$L/driver-XXXXXXXX")
exec > >(tee -a "$attempt/status.log") 2>&1
trap 'echo "EXIT $? $(date -Is)"' EXIT
echo "START $(date -Is) $attempt"
for mode in run repeat; do
  for scope in online panel; do
    sha256sum -c "$L/before.sha256" --quiet
    tag="$mode-$scope"
    "$MP" - "$G" "$mode" "$scope" > "$attempt/$tag.queue" <<'PY'
from pathlib import Path
import sys
from experiments.mars_ab_v23 import tasks
root,mode,scope=sys.argv[1:]
for i,g,a in tasks("batch"):
    if (a=="panel")!=(scope=="panel"):
        continue
    p=Path(root)/"batch"/f"{i}-{g}-{a}"
    if not (p/(mode+".json")).exists():
        print(i,g,a,mode)
PY
    echo "$tag $(date -Is) $(wc -l < "$attempt/$tag.queue")"
    xargs -r -P24 -n4 "$MP" -m experiments.mars_ab_v23 "$G" batch < "$attempt/$tag.queue" > "$attempt/$tag.log" 2>&1
  done
done
sha256sum -c "$L/before.sha256" --quiet
echo "AUDIT $(date -Is)"
seq 0 15 | xargs -P16 -n1 "$MP" -m experiments.audit_mars_ab_v23 "$G" batch > "$attempt/audit.log" 2>&1
"$MP" -m experiments.audit_mars_ab_v23 "$G" batch summary
sha256sum "$G/batch/"*.json "$G/batch/"*/*.json > "$attempt/after.sha256"
sha256sum -c "$attempt/after.sha256" --quiet
echo "VERIFIED $(date -Is)"
if test -e "$L/readout.sha256"; then
  sha256sum -c "$L/readout.sha256" --quiet
  "$MP" -m experiments.readout_mars_ab_v23 "$G"
fi
