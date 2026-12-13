"""Device revision and mixed-lineage custody for the v3.7 scientific protocol."""

from hashlib import sha256
import json
from pathlib import Path

from experiments.alfworld_kecrl_v1_evaluator import verify_freeze
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, GPU1, HASH, ROOT, cell_key, cells, local_path, pinned_json
from experiments.alfworld_kecrl_v37_custody import (
    BINDINGS, CONTROL as LEGACY_CONTROL, FINAL_RELEASE, FREEZE as LEGACY_FREEZE, _reject_final,
    isolate, require_unreleased, run_directory, stage1_binding as legacy_binding,
)
from experiments.alfworld_kecrl_v37_scorer import inspect_run
from src.environments.alfworld_kecrl_adapter_v3 import encoded


GPU0 = "GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe"
GPU_LOCKS = {GPU0: "gpu0.lock", GPU1: "gpu1.lock"}
MIN_FREE_MIB = 4096
FREEZE = ROOT / "configs/alfworld_kecrl_v1_formal_freeze_v38_2026-12-13.json"
CONTROL = CHECKPOINTS / "v38-supervision"
STAGE1_SEAL = CONTROL / "stage1-seal.json"
LEGACY_CLOCK = LEGACY_CONTROL / "wall-clock.json"


def phase_cells(config):
    primary, reverse, noise = [], [], []
    for row in config["matrix"]:
        method, order, rate, detector = (row[key] for key in ("method", "order", "fp_rate", "detector"))
        phase = reverse if order == "reverse" else primary if (order, rate, detector) == ("default", 0, "trivalent") else noise
        phase.extend(cell_key(method, seed, order, rate, detector) for seed in config["protocol"]["seeds"])
    return primary, reverse + noise


def stage1_binding(path, binding_sha, freeze_sha):
    config = verify_freeze(FREEZE, freeze_sha)
    _reject_final(str(path))
    if (config["schema"] != "alfworld-kecrl-v1-formal-freeze.v38" or config["parent"] != str(LEGACY_FREEZE.relative_to(ROOT))
            or config["stage1_binding_sha256"] != binding_sha):
        raise PermissionError("v3.8 requires the pinned v3.7 scientific authorization")
    parent, binding = legacy_binding(path, binding_sha, config["parent_sha256"])
    if any(config[key] != parent[key] for key in ("protocol", "matrix", "wall_clock")):
        raise PermissionError("device revision changed the scientific protocol or wall-clock ceilings")
    primary, secondary = phase_cells(config)
    historical = config["legacy_seals_sha256"]
    if ((len(primary), len(secondary)) != (40, 75) or set(historical) != set(primary[:33])
            or not all(HASH.fullmatch(pin) for pin in historical.values())):
        raise PermissionError("v3.8 requires the exact 33 historical training seals")
    return config, binding


def device_node(snapshot):
    minor = snapshot["minor_number"]
    if snapshot["gpu_uuid"] not in GPU_LOCKS or type(minor) is not int or minor < 0:
        raise PermissionError("invalid physical device route")
    return Path(f"/dev/nvidia{minor}")


def isolate_training(directory, scratch, snapshot):
    isolate("train", directory, scratch, gpu=device_node(snapshot))


def device_provenance(cell, freeze_sha, binding_sha, gpu_uuid=None):
    path = local_path(run_directory(cell) / "device-provenance-v38.json", (CHECKPOINTS,))
    if gpu_uuid is not None and gpu_uuid not in GPU_LOCKS:
        raise PermissionError("unapproved GPU UUID")
    expected = dict(schema="alfworld-v38-device-provenance", cell=cell, freeze_sha256=freeze_sha, binding_sha256=binding_sha)
    if not path.exists() and gpu_uuid is not None:
        durable_write(path, encoded({**expected, "gpu_uuid": gpu_uuid}), exclusive=True)
        path.chmod(0o444)
    raw = path.read_bytes()
    record = json.loads(raw)
    card = record.get("gpu_uuid")
    if (path.stat().st_mode & 0o222 or card not in GPU_LOCKS or record != {**expected, "gpu_uuid": card}
            or (gpu_uuid is not None and card != gpu_uuid)):
        raise PermissionError("invalid device provenance or attempted mid-cell GPU switch")
    return dict(revision="v3.8", gpu_uuid=card, provenance_sha256=sha256(raw).hexdigest())


def inspect_cell(config, binding, cell, freeze_sha, binding_sha):
    path = local_path(run_directory(cell) / "training-seal.json", (CHECKPOINTS,))
    if path.stat().st_mode & 0o222 or any((path.parent / name).exists() for name in ("inflight.json", "quarantined.json")):
        raise PermissionError("cannot audit an uncommitted training journal")
    raw = path.read_bytes()
    journal_sha = sha256(raw).hexdigest()
    legacy_pin = config["legacy_seals_sha256"].get(cell)
    if legacy_pin is not None:
        if journal_sha != legacy_pin:
            raise PermissionError("historical training seal digest changed")
        origin = config["parent_sha256"]
        device = dict(revision="v3.7", gpu_uuid=GPU1)
    else:
        origin = freeze_sha
        device = device_provenance(cell, freeze_sha, binding_sha)
    journal = json.loads(raw)
    receipt = inspect_run(config, binding, cell, journal, origin, binding_sha)
    return journal, dict(path=str(path), sha256=journal_sha, device=device, **receipt)


def seal_stage1(config, binding, freeze_sha, binding_sha):
    path = local_path(STAGE1_SEAL, (CHECKPOINTS,))
    keys = sorted(cells(config))
    if path.exists():
        raise PermissionError("Stage 1 matrix already sealed")
    if not all((run_directory(cell) / "training-seal.json").is_file() for cell in keys):
        return None
    require_unreleased()
    rows = {cell: inspect_cell(config, binding, cell, freeze_sha, binding_sha)[1] for cell in keys}
    payload = encoded(dict(schema="alfworld-v38-stage1-seal", freeze_sha256=freeze_sha,
                           stage1_binding_sha256=binding_sha, runs=rows))
    durable_write(path, payload, exclusive=True)
    path.chmod(0o444)
    return sha256(payload).hexdigest()


def verified_inputs(config, binding, cell, freeze_sha, binding_sha, seal_sha, permit_path, permit_sha):
    permit = pinned_json(local_path(permit_path, BINDINGS), permit_sha)
    expected = dict(schema="alfworld-v38-stage2-permit", status="authorized", freeze_sha256=freeze_sha,
                    stage1_binding_sha256=binding_sha, stage1_seal_sha256=seal_sha)
    reference = permit.get("final_manifest")
    if (permit != {**expected, "final_manifest": reference} or not isinstance(reference, dict)
            or set(reference) != {"path", "sha256"} or reference["path"] != str(FINAL_RELEASE)
            or not isinstance(reference["sha256"], str) or not HASH.fullmatch(reference["sha256"])):
        raise PermissionError("Stage 2 requires an independent v3.8 permit for this mixed seal")
    path = local_path(STAGE1_SEAL, (CHECKPOINTS,))
    index = pinned_json(path, seal_sha)
    header = dict(schema="alfworld-v38-stage1-seal", freeze_sha256=freeze_sha, stage1_binding_sha256=binding_sha)
    rows = index["runs"]
    if index != {**header, "runs": rows} or set(rows) != cells(config) or path.stat().st_mode & 0o222:
        raise PermissionError("incomplete or mutable mixed Stage 1 seal")
    journal, receipt = inspect_cell(config, binding, cell, freeze_sha, binding_sha)
    if receipt != rows[cell]:
        raise PermissionError("mixed Stage 1 journal does not match its audited commitment")
    return journal, reference
