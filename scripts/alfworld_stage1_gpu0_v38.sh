#!/usr/bin/env bash
set -euo pipefail

root=/home/zl202621/kecrl_ssd/KECRL
[[ $(pwd -P) == "$root" && ${KECRL_ROOT:-} == "$root" && ${TMPDIR:-} == "$root/tmp" ]]
py=third_party/alfworld-20261211/.venv/bin/python
binding=configs/alfworld_kecrl_v1_stage1_binding_v38.json
freeze_sha=a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084
binding_sha=77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4
gpu=GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe
log_dir=logs/alfworld-kecrl-v1/v38-stage1-gpu0
mkdir -p -- "$log_dir"
exec >>"$log_dir/run.log" 2>&1

printf 'supervisor_chain_pid=%s utc=%s\n' "$$" "$(date -u +%FT%TZ)"
for phase in A B; do
    printf 'begin Stage %s utc=%s\n' "$phase" "$(date -u +%FT%TZ)"
    "$py" -B -m experiments.alfworld_kecrl_v38_supervisor \
        --stage train --phase "$phase" --gpu-uuid "$gpu" --workers 8 \
        --freeze-sha "$freeze_sha" --binding "$binding" --binding-sha "$binding_sha"
done
sha256sum checkpoints/alfworld-kecrl-v1/v38-supervision/stage1-seal.json
