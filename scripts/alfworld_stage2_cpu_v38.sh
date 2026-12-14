#!/usr/bin/env bash
set -euo pipefail
umask 077

root=/home/zl202621/kecrl_ssd/KECRL
[[ $(pwd -P) == "$root" && ${KECRL_ROOT:-} == "$root" && ${TMPDIR:-} == "$root/tmp" ]]
[[ ${CUDA_VISIBLE_DEVICES-unset} == "" ]]
permit_sha=${1:?Stage 2 permit SHA256 required}
py=third_party/alfworld-20261211/.venv/bin/python
binding=configs/alfworld_kecrl_v1_stage1_binding_v38.json
freeze_sha=a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084
binding_sha=77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4
seal_sha=97b4265a7c054d8999f5fa14d54d84de658db86db759672aee6ba106e236d979
permit=configs/alfworld_kecrl_v1_stage2_permit_v38.json
log_dir=logs/alfworld-kecrl-v1/v38-stage2-cpu

plan=$("$py" -B - "$binding" "$binding_sha" "$freeze_sha" "$seal_sha" "$permit" "$permit_sha" "$log_dir" <<'PY'
from pathlib import Path
import sys
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, local_path, pinned_json
from experiments.alfworld_kecrl_v38_custody import STAGE1_SEAL, phase_cells, run_directory, stage1_binding, verified_inputs

binding, binding_sha, freeze_sha, seal_sha, permit, permit_sha, log_dir = sys.argv[1:]
config, authorization = stage1_binding(binding, binding_sha, freeze_sha)
first, second = phase_cells(config)
keys = first + second
if (len(first), len(second), len(set(keys))) != (40, 75, 115):
    raise PermissionError("wrong Stage 2 matrix")
seal = pinned_json(local_path(STAGE1_SEAL, (CHECKPOINTS,)), seal_sha)
if set(seal["runs"]) != set(keys):
    raise PermissionError("incomplete Stage 1 seal")
_, reference = verified_inputs(config, authorization, keys[0], freeze_sha, binding_sha, seal_sha, permit, permit_sha)
manifest = local_path(reference["path"], ("results/alfworld-kecrl-v1",))
if manifest.stat().st_mode & 0o777 != 0o444:
    raise PermissionError("released manifest must be read-only")
for key in keys:
    if (local_path(run_directory(key), (CHECKPOINTS,)) / "final-evaluation-started.json").exists():
        raise PermissionError("Stage 2 already started")
out = local_path(log_dir, ("logs/alfworld-kecrl-v1",))
out.mkdir(parents=True, exist_ok=True)
for name in ("batch-started", "run.log"):
    if (out / name).exists() or (out / name).is_symlink():
        raise FileExistsError(out / name)
print("\n".join(keys))
PY
)

(set -C; printf 'pid=%s permit=%s utc=%s\n' "$$" "$permit_sha" "$(date -u +%FT%TZ)" > "$log_dir/batch-started")
exec >>"$log_dir/run.log" 2>&1
printf 'Stage 2 CPU batch pid=%s utc=%s\n' "$$" "$(date -u +%FT%TZ)"
ordinal=0
while IFS= read -r cell; do
    ordinal=$((ordinal + 1))
    printf -v stem 'cell-%03d' "$ordinal"
    stdout=$(mktemp -- "$log_dir/$stem.stdout.pending.XXXXXX")
    printf 'score %d/115 %s\n' "$ordinal" "$cell"
    "$py" -B -m experiments.alfworld_kecrl_v38_supervisor \
        --stage score --cell "$cell" --workers 1 \
        --binding "$binding" --binding-sha "$binding_sha" --freeze-sha "$freeze_sha" \
        --stage1-seal-sha "$seal_sha" --permit "$permit" --permit-sha "$permit_sha" >"$stdout"
    "$py" -B - "$stdout" "$log_dir/$stem.json" "$cell" <<'PY'
import json
import os
from pathlib import Path
import sys
from experiments.alfworld_kecrl_v3_checkpoint import durable_write

source, target, cell = sys.argv[1:]
payload = Path(source).read_bytes()
score = json.loads(payload)
if (score["cell"] != cell or len(score["scores"]) != 120 or score["ledger"]["resets"]["final_test"] != 120
        or score["ledger"]["total"] > 48000):
    raise ValueError("incomplete or unbound scoring result")
durable_write(Path(target), payload, exclusive=True)
os.chmod(target, 0o444)
Path(source).unlink()
PY
done <<<"$plan"
[[ $ordinal == 115 ]]
printf 'Stage 2 complete 115/115 utc=%s\n' "$(date -u +%FT%TZ)"
