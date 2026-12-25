#!/usr/bin/env bash
set -euo pipefail
cd /data/zl202621/KECRL
source scripts/storage_env.sh
id=mars-icml-v25-20261224
G=$PWD/results/$id
L=$PWD/logs/$id
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
exec 9>"$L/batch.lock"
flock -n 9 || exit 75
attempt=$(mktemp -d "$L/driver-XXXXXXXX")
exec > >(tee -a "$attempt/status.log") 2>&1
trap 'echo "EXIT $? $(date -Is)"' EXIT
verify_inputs() {
  sha256sum --quiet -c "$L"/{inputs,frozen}.sha256
  test -w "$G"
}
verify_inputs
"$MP" -m experiments.mars_icml_v25 "$G" batch queue > "$attempt/online.queue"
awk '!seen[$1]++{print $1,"panel"}' "$attempt/online.queue" > "$attempt/panel.queue"
cut -d ' ' -f1 "$attempt/panel.queue" > "$attempt/roots"
test "$(wc -l < "$attempt/online.queue")" -eq 2480
test "$(wc -l < "$attempt/roots")" -eq 80
for part in online panel; do
  for mode in run repeat; do
    echo "$part $mode $(date -Is)"
    verify_inputs
    xargs -r -n2 -P24 "$MP" -m experiments.mars_icml_v25 "$G" batch "$mode" < "$attempt/$part.queue" > "$attempt/$part-$mode.log" 2>&1
  done
  verify_inputs
  if [[ $part == online ]]; then
    echo "audit online $(date -Is)"
    xargs -n1 -P20 "$MP" -m experiments.audit_mars_icml_v25 "$G" batch < "$attempt/roots" > "$attempt/audit.log" 2>&1
    "$MP" -m experiments.audit_mars_icml_v25 "$G" batch collect
    sha256sum "$G/batch/"online*.json "$G/batch/"*/*.json > "$attempt/online.sha256"
    sha256sum -c --quiet "$attempt/online.sha256"
  fi
done
echo "scoring $(date -Is)"
sha256sum -c --quiet "$attempt/online.sha256"
xargs -n1 -P20 "$MP" -m experiments.score_mars_icml_v25 "$G" batch < "$attempt/roots" > "$attempt/scoring.log" 2>&1
"$MP" -m experiments.score_mars_icml_v25 "$G" batch summary
verify_inputs
"$MP" -m experiments.release_mars_icml_v25 "$G" finish
sha256sum "$G/batch/"*.json "$G/batch/"report.md "$G/batch/"*/*.json > "$attempt/results.sha256"
sha256sum --quiet -c "$attempt/results.sha256"
echo "complete $(date -Is)"
