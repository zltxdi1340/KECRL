#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
  echo 'usage: bash scripts/alfworld_v5_formal_fanout.sh {stage1|stage2|s1} FREEZE_SHA PERMIT_JSON PERMIT_SHA' >&2
  exit 2
fi
v5_mode=$1
v5_freeze=$2
v5_permit=$3
v5_permit_sha=$4
v5_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd -- "$v5_root"
v5_run=(bash scripts/with_alfworld_v5_storage.sh -m experiments.alfworld_kecrl_v5_execution
        --freeze-sha "$v5_freeze" --permit "$v5_permit" --permit-sha "$v5_permit_sha")

case "$v5_mode" in
  s1) exec "${v5_run[@]}" --stage s1 ;;
  stage1) "${v5_run[@]}" --stage prepare; v5_stage=train ;;
  stage2) v5_stage=score ;;
  *) exit 2 ;;
esac
v5_pids=()
for v5_shard in {0..19}; do
  "${v5_run[@]}" --stage "$v5_stage" --shard-index "$v5_shard" &
  v5_pids+=("$!")
done
v5_failed=0
for v5_pid in "${v5_pids[@]}"; do
  wait "$v5_pid" || v5_failed=1
done
[[ $v5_failed == 0 ]]
exec "${v5_run[@]}" --stage "seal-$v5_stage"
