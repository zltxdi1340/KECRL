#!/usr/bin/env bash
set -euo pipefail

cd /home/zl202621/kecrl_ssd/KECRL
export CUDA_VISIBLE_DEVICES=""
N=20
RUN_STAGE=train
FREEZE_SHA=63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924
BIND_PATH=configs/alfworld_kecrl_v4_stage1_binding.json
BIND_SHA=7d1e81c246db15aad6356989c1389d594968866139ab7f05f93fa6db4fb8bd4f

logs=logs/alfworld-kecrl-v1/v4-cpu
mkdir -p "$logs"
exec >>"$logs/stage1-cpu20.log" 2>&1
printf '[%s] Stage 1 launcher PID %s, CUDA_VISIBLE_DEVICES=%q, %s shards\n' \
  "$(date -Is)" "$$" "$CUDA_VISIBLE_DEVICES" "$N"

run=(scripts/with_storage.sh env CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
     PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
     PYTHONPATH="$PWD/cache/alfworld-v4-torch/runtime"
     third_party/alfworld-20261211/.venv/bin/python -m experiments.alfworld_kecrl_v4_supervisor)
opts=(--stage "$RUN_STAGE" --workers 1 --num-shards "$N"
      --freeze-sha "$FREEZE_SHA" --binding "$BIND_PATH" --binding-sha "$BIND_SHA")

printf '[%s] Starting --prepare-only for five seeds\n' "$(date -Is)"
"${run[@]}" "${opts[@]}" --prepare-only
printf '[%s] Preparation sealed, starting %s static shards\n' "$(date -Is)" "$N"

pids=()
for ((k=0; k<N; k++)); do
  "${run[@]}" "${opts[@]}" --shard-index "$k" >>"$logs/$RUN_STAGE-N$N-$k.log" 2>&1 &
  pids+=("$!")
  printf 'Shard %s PID %s\n' "$k" "$!"
done

failed=0
for k in "${!pids[@]}"; do
  if wait "${pids[$k]}"; then
    printf '[%s] Shard %s sealed\n' "$(date -Is)" "$k"
  else
    code=$?
    printf '[%s] Shard %s exited %s\n' "$(date -Is)" "$k" "$code" >&2
    failed=1
  fi
done
(( failed == 0 )) || exit 1

printf '[%s] Aggregating Stage 1 seals\n' "$(date -Is)"
"${run[@]}" "${opts[@]}" --aggregate-seal
