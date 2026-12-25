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
exec 9>"$L/probe.lock"
flock -n 9 || exit 75
attempt=$(mktemp -d "$L/probe-XXXXXXXX")
exec > >(tee -a "$attempt/status.log") 2>&1
trap 'echo "EXIT $? $(date -Is)"' EXIT
for stage in smoke batch; do
  for k in before probe; do sha256sum -c "$L/$k.sha256" --quiet; done
  "$MP" -c "from experiments.mars_ab_v23 import B_ARMS,GROUPS; [print(i,a) for i in range(GROUPS['$stage'][0]) for a in B_ARMS]" > "$attempt/$stage.queue"
  for mode in run repeat; do
    echo "$stage $mode $(date -Is)"
    xargs -r -n2 -P24 "$MP" -m experiments.mars_probe_v231 "$G" "$stage" "$mode" < "$attempt/$stage.queue" > "$attempt/$stage-$mode.log" 2>&1
  done
  cut -d ' ' -f1 "$attempt/$stage.queue"|uniq|xargs -n1 -P16 "$MP" -m experiments.mars_probe_v231 "$G" "$stage" score > "$attempt/$stage-score.log" 2>&1
  "$MP" -m experiments.mars_probe_v231 "$G" "$stage" report
  sha256sum "$G/probe-v231/$stage/"*.json "$G/probe-v231/$stage/"*/*.json > "$attempt/$stage.sha256"
done
