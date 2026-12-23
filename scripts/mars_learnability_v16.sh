#!/usr/bin/env bash
set -eo pipefail
source scripts/storage_env.sh
set -C
T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
P=$T/mpy/bin/python
G=$PWD/results/"${1:?new directory id}"
L=$PWD/logs/"$1"
mkdir -p "$G" "$L"
check_files() {
    sha256sum --quiet -c logs/mars-v14-20261223/before.sha256 "$L"/{before,split}.sha256
}
run_phase() {
    local phase=$1
    check_files
    mkdir "$G/$phase"
    seq "$2" "$3" | xargs -n 1 -P 6 "$P" -m experiments.mars_learnability_v16 "$G" "$phase" > "$L/$phase.log" 2>&1
    check_files
    find "$G/$phase" -type f -print0 | sort -z | xargs -0 sha256sum > "$L/$phase.sha256"
    tail -3 "$L/$phase.log"
}
case "$2" in
learn)
    sha256sum --quiet -c logs/mars-v15b-20261223/receipts.sha256 logs/mars-v14-20261223/before.sha256
    sha256sum docs/mars-v16-20261223/protocol.md scripts/mars_learnability_v16.sh src/algorithms/{library_capacity,skill_learnability}.py experiments/mars_{learnability_v16,capacity_v15b,capacity_audit_v15b,growth_v14,growth_audit_v14}.py tests/test_skill_learnability_v16.py logs/mars-v14-20261223/before.sha256 > "$L/before.sha256"
    "$P" -m experiments.mars_learnability_v16 "$G" split
    sha256sum "$G"/{public,exam}.json > "$L/split.sha256"
    run_phase panel 200 247
    run_phase learn 300 323
    ;;
evaluate)
    sha256sum --quiet -c "$L"/{panel,learn,analysis,precheck}.sha256
    run_phase evaluate 300 323
    ;;
*) exit 2;;
esac
