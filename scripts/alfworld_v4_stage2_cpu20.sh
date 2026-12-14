#!/usr/bin/env bash
set -euo pipefail

cd /home/zl202621/kecrl_ssd/KECRL
export CUDA_VISIBLE_DEVICES=""
N=20
RUN_STAGE=score
FREEZE_SHA=63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924
BIND_PATH=configs/alfworld_kecrl_v4_stage1_binding.json
BIND_SHA=7d1e81c246db15aad6356989c1389d594968866139ab7f05f93fa6db4fb8bd4f
STAGE1_SEAL_SHA=a80a99aa7ec5d261e3630bb5d27f89905113062c7a7bf2694bb4ecaced6007dd
STAGE2_PERMIT_PATH=configs/alfworld_kecrl_v4_stage2_permit.json
STAGE2_PERMIT_SHA=e8572cb39af781a8f943077d8049b4393d7ce31a3c1c0fd3d364179514f72bb3

logs=logs/alfworld-kecrl-v1/v4-cpu
output=checkpoints/alfworld-kecrl-v1/v4-cpu
for path in "$output/score" "$output/scratch/score" "$output/stage2-seal.json" "$output/score-aggregate.lock"; do
  if [[ -e "$path" || -L "$path" ]]; then
    printf 'Stage 2 requires a fresh launch. Found %s\n' "$path" >&2
    exit 1
  fi
done
mkdir -p "$logs"
set -o noclobber
exec >"$logs/stage2-cpu20.log" 2>&1
echo "[$(date -Is)] Stage 2 launcher PID $$, CUDA_VISIBLE_DEVICES='', $N shards"

run=(scripts/with_storage.sh env CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
     PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
     PYTHONPATH="$PWD/cache/alfworld-v4-torch/runtime"
     third_party/alfworld-20261211/.venv/bin/python -m experiments.alfworld_kecrl_v4_supervisor)
opts=(--stage "$RUN_STAGE" --workers 1 --num-shards "$N"
      --freeze-sha "$FREEZE_SHA" --binding "$BIND_PATH" --binding-sha "$BIND_SHA"
      --stage1-seal-sha "$STAGE1_SEAL_SHA" --permit "$STAGE2_PERMIT_PATH" --permit-sha "$STAGE2_PERMIT_SHA")

pids=()
for ((k=0; k<N; k++)); do
  "${run[@]}" "${opts[@]}" --shard-index "$k" >"$logs/$RUN_STAGE-N$N-$k.log" 2>&1 &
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

printf '[%s] Aggregating Stage 2 seals\n' "$(date -Is)"
"${run[@]}" "${opts[@]}" --aggregate-seal
