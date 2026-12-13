"""Device admission, inherited budgets, and mixed Stage 1/Stage 2 custody."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.alfworld_kecrl_baselines_v1 import METHODS
from experiments.alfworld_kecrl_v3_production import make_banks
from experiments.alfworld_kecrl_v3_supervisor import WallClock
from experiments import alfworld_kecrl_v37_custody as previous
from experiments.alfworld_kecrl_v37_production import surface_banks
from experiments import alfworld_kecrl_v38_custody as custody
from experiments import alfworld_kecrl_v38_supervisor as supervisor
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger
from src.environments.alfworld_kecrl_adapter_v3 import encoded


BINDING = "configs/alfworld_kecrl_v1_stage1_binding_v37.json"
BINDING_SHA = "77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4"
LEGACY_SHA = "eec2637408f15672d85da3c5053ae4eec788c66b378ea98932c7d268f06a22b9"
REVISED_SHA = "a" * 64


@pytest.mark.parametrize("free,admitted", [(4096, True), (4095, False)])
def test_admission_uses_headroom_and_records_external_processes(monkeypatch, capsys, free, admitted):
    def nvidia(args, *, text):
        assert args == ["nvidia-smi", "-i", custody.GPU0, "-q", "-x"] and text
        return f"""<nvidia_smi_log><driver_version>580</driver_version><gpu>
        <uuid>{custody.GPU0}</uuid><minor_number>1</minor_number><product_name>RTX 4090</product_name>
        <fb_memory_usage><total>49140 MiB</total><used>45000 MiB</used><free>{free} MiB</free></fb_memory_usage>
        <processes><process_info><pid>2580363</pid><type>C</type><process_name>python</process_name>
        <used_memory>552 MiB</used_memory></process_info></processes>
        </gpu></nvidia_smi_log>"""

    monkeypatch.setattr(supervisor.subprocess, "check_output", nvidia)
    if admitted:
        assert supervisor.admit_gpu(custody.GPU0, "cell")["memory_free_mib"] == 4096
    else:
        with pytest.raises(PermissionError, match="4096 MiB"):
            supervisor.admit_gpu(custody.GPU0, "cell")
    entry = json.loads(capsys.readouterr().out)
    assert entry["processes"] == [{"pid": "2580363", "type": "C", "process_name": "python", "used_memory": "552 MiB"}]
    assert entry["gpu_uuid"] == custody.GPU0


def test_gpu0_landlock_uses_driver_minor_not_physical_ordinal(tmp_path, monkeypatch):
    paths = {}
    original_exists = Path.exists
    monkeypatch.setattr(Path, "exists", lambda path: True if path == Path("/dev/nvidia1") else original_exists(path))
    monkeypatch.setattr(previous, "runtime_imports", lambda _: None)
    monkeypatch.setattr(previous, "landlock", lambda readable, writable: paths.update(readable=readable, writable=writable))
    custody.isolate_training(tmp_path, tmp_path, dict(gpu_uuid=custody.GPU0, minor_number=1))
    assert Path("/dev/nvidia1") in paths["writable"]
    assert Path("/dev/nvidia0") not in paths["writable"]
    assert any(path.name == "train" for path in paths["readable"])
    assert all(path.name != "valid_unseen" for path in paths["readable"])
    assert supervisor.lock_path(custody.GPU0).name == "gpu0.lock"
    assert supervisor.lock_path(custody.GPU1).name == "gpu1.lock"


def test_wall_clock_carries_forward_history_without_mutating_it(tmp_path, monkeypatch):
    legacy_path = tmp_path / "old.json"
    legacy = WallClock(legacy_path, dict(freeze=LEGACY_SHA, binding=BINDING_SHA))
    legacy.runs["old-cell"] = 4750
    legacy.save()
    historical_bytes = legacy_path.read_bytes()
    monkeypatch.setattr(supervisor, "LEGACY_CLOCK", legacy_path)
    monkeypatch.setattr(supervisor, "CONTROL", tmp_path)
    monkeypatch.setattr(supervisor, "local_path", lambda path, _: path)
    config = dict(parent_sha256=LEGACY_SHA, legacy_wall_clock_sha256=sha256(historical_bytes).hexdigest())
    opts = SimpleNamespace(freeze_sha=REVISED_SHA, binding_sha=BINDING_SHA)
    clock = supervisor.wall_clock(config, opts)
    assert clock.reserve("old-cell") == 50
    clock.settle("old-cell", 50, 20)
    assert supervisor.wall_clock(config, opts).runs == {"old-cell": 4770}
    assert legacy_path.read_bytes() == historical_bytes


def sample_journal(config, cell, origin):
    protocol = config["protocol"]
    method, seed, order, rate, detector = cell.split(":")
    tasks = protocol["orders"][order]
    banks = make_banks(protocol, METHODS[method][0], BINDING_SHA)
    knowledge = {kind: bank.evolution.to_dict() for kind, bank in banks.items()}
    surfaces = {kind: bank.evolution.to_dict() for kind, bank in surface_banks(protocol, method, BINDING_SHA).items()}
    confirmed = {kind: list(bank.evolution.confirmed_mechanism_ids()) for kind, bank in banks.items()}
    events, snapshots = [], []
    for position, task in enumerate(tasks):
        events.extend((dict(event="position", position=position, task=task), dict(event="snapshot", modules={})))
        snapshots.append(dict(task=task, modules={}, arm_events=position + 1, knowledge=confirmed))
    caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}
    return dict(mode="formal", cell=cell, method=method, seed=int(seed), order=order, fp_rate=float(rate), detector=detector,
                sealed=True, freeze_sha256=origin, binding_sha256=BINDING_SHA, snapshots=snapshots, probes=[],
                events=events, arm_events=[dict(op="begin")] * len(tasks), caps=caps, bank_status=knowledge,
                knowledge_snapshots=[knowledge] * len(tasks), surface_snapshots=[surfaces] * len(tasks),
                ledger=InteractionLedger(protocol["budget"]["max_steps_per_run"]).snapshot())


def test_115_mixed_seals_use_original_scientific_audit_and_stage2_gate(tmp_path, monkeypatch):
    parent, binding = previous.stage1_binding(BINDING, BINDING_SHA, LEGACY_SHA)
    primary, secondary = custody.phase_cells(parent)
    old = set(primary[:33])
    config = {**parent, "parent_sha256": LEGACY_SHA, "legacy_seals_sha256": {}}
    root = tmp_path / "runs"
    monkeypatch.setattr(custody, "STAGE1_SEAL", tmp_path / "stage1-seal.json")
    monkeypatch.setattr(custody, "run_directory", lambda cell: root / sha256(cell.encode()).hexdigest())
    monkeypatch.setattr(custody, "local_path", lambda path, _: Path(path))
    monkeypatch.setattr(custody, "require_unreleased", lambda: None)

    assert custody.seal_stage1(config, binding, REVISED_SHA, BINDING_SHA) is None
    for index, cell in enumerate(primary + secondary):
        directory = custody.run_directory(cell)
        directory.mkdir(parents=True)
        path = directory / "training-seal.json"
        path.write_bytes(encoded(sample_journal(config, cell, LEGACY_SHA if cell in old else REVISED_SHA)))
        path.chmod(0o444)
        if cell in old:
            config["legacy_seals_sha256"][cell] = sha256(path.read_bytes()).hexdigest()
        else:
            custody.device_provenance(cell, REVISED_SHA, BINDING_SHA, [custody.GPU0, custody.GPU1][index % 2])

    pin = custody.seal_stage1(config, binding, REVISED_SHA, BINDING_SHA)
    rows = json.loads(custody.STAGE1_SEAL.read_bytes())["runs"]
    assert Counter(row["device"]["revision"] for row in rows.values()) == {"v3.7": 33, "v3.8": 82}
    assert {row["device"]["gpu_uuid"] for row in rows.values() if row["device"]["revision"] == "v3.8"} == set(custody.GPU_LOCKS)
    permit = tmp_path / "test-only-stage2-permit.json"
    reference = dict(path=str(custody.FINAL_RELEASE), sha256="e" * 64)
    permit.write_bytes(encoded(dict(schema="alfworld-v38-stage2-permit", status="authorized", freeze_sha256=REVISED_SHA,
                                    stage1_binding_sha256=BINDING_SHA, stage1_seal_sha256=pin, final_manifest=reference)))
    for cell in (primary[32], primary[33]):
        journal, bound = custody.verified_inputs(config, binding, cell, REVISED_SHA, BINDING_SHA,
                                                 pin, permit, sha256(permit.read_bytes()).hexdigest())
        assert journal["freeze_sha256"] == (LEGACY_SHA if cell in old else REVISED_SHA) and bound == reference

    path = custody.run_directory(primary[32]) / "training-seal.json"
    original = path.read_bytes()
    path.chmod(0o644)
    path.write_bytes(original + b"\n")
    path.chmod(0o444)
    with pytest.raises(PermissionError, match="historical training seal digest changed"):
        custody.inspect_cell(config, binding, primary[32], REVISED_SHA, BINDING_SHA)
