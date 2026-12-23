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
case "$2" in
learn)
    sha256sum --quiet -c logs/mars-v13-20261223/{before,receipts}.sha256
    sha256sum docs/mars-v14-20261223/protocol.md scripts/mars_growth_v14.sh src/{skills,environments}/mars_workshop_v14.py experiments/mars_growth_v14.py tests/test_mars_growth_v14.py experiments/mars_matrix_v13.py experiments/mars_decision_v11.py src/knowledge/{adaptive_intervention,intervention_goals}.py src/skills/{intervention_spi,mars_position_v11,models}.py src/planning/intervention.py src/environments/mars_schema_v10.py "$T"/Mars/mars/*.py "$T"/Mars/final_world/world_terr_npc_ach/world.yaml > "$L/before.sha256"
    "$P" -m experiments.mars_growth_v14 "$G" split
    sha256sum "$G"/{public,exam}.json > "$L/split.sha256"
    ;;
labels)
    sha256sum --quiet -c "$L"/{learn,analysis,precheck}.sha256
    ;;
*) exit 2;;
esac
sha256sum --quiet -c "$L"/{before,split}.sha256
mkdir "$G/$2"
seq 0 23 | xargs -n 1 -P 6 "$P" -m experiments.mars_growth_v14 "$G" "$2" > "$L/$2.log" 2>&1
sha256sum --quiet -c "$L"/{before,split}.sha256
sha256sum "$G/$2"/*/{records.json,world_terr_npc_ach/world.yaml} > "$L/$2.sha256"
tail -3 "$L/$2.log"
