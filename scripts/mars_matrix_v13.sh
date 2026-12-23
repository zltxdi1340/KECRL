#!/usr/bin/env bash
set -eo pipefail
source scripts/storage_env.sh
set -C
T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
P=$T/mpy/bin/python
G=$PWD/results/"${1:?new run id}"
L=$PWD/logs/"$1"
mkdir -p "$G" "$L"
digest_file() { sha256sum "$1" | cut -d' ' -f1; }
verify_stage() { sha256sum --quiet -c "$L/$1.sha256"; }
run_stage() {
    local name=$1
    shift
    verify_stage before
    "$P" -m experiments.mars_matrix_v13 "$G" "$name" "$@" 2>&1 | tee -a "$L/$name.log"
    sha256sum "$G/$name/"*.json > "$L/$name.sha256"
    verify_stage "$name"
}
case "$2" in
predict)
    sha256sum --quiet -c logs/mars-adaptive-20261222/before-score.sha256 logs/mars-{schema,decision,sharing}-20261222/before.sha256
    git -C "$T/Mars" rev-parse HEAD > "$L/native.txt"
    grep -qx d705e19f299a2303ff962121bf927949a58776c6 "$L/native.txt"
    sha256sum docs/mars-v13-20261223/protocol.md scripts/mars_matrix_v13.sh experiments/mars_matrix_v13.py tests/test_mars_matrix_v13.py src/environments/mars_fixtures_v13.py logs/mars-adaptive-20261222/before-score.sha256 logs/mars-{schema,decision,sharing}-20261222/before.sha256 "$L/native.txt" "$T"/Mars/mars/*.py "$T"/Mars/mars/data.yaml > "$L/before.sha256"
    run_stage split
    run_stage choose "$(digest_file "$G/split/public.json")"
    verify_stage split
    run_stage predict "$(digest_file "$G/split/exam.json")" "$(digest_file "$G/choose/records.json")"
    ;;
labels)
    for s in before split choose predict analysis precheck; do verify_stage "$s"; done
    run_stage labels "$(digest_file "$G/split/exam.json")" "$(digest_file "$G/choose/records.json")" "$(digest_file "$G/predict/records.json")"
    ;;
*) exit 2;;
esac
