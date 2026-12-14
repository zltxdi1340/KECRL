"""CPU static-shard, public role separation and two-stage sealing regressions."""

from dataclasses import asdict
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments import alfworld_kecrl_v4_custody as custody
from experiments import alfworld_kecrl_v4_supervisor as supervisor
from experiments.alfworld_kecrl_baselines_v1 import METHODS, make_arm
from experiments.alfworld_kecrl_skills_v1 import Decision, policy_loss
from experiments.alfworld_kecrl_v4_control import InstanceDetector, atom, choices, dispatch, qualify, request
from experiments.alfworld_kecrl_v4_driver import BoundPolicy, CONFIG, PlanningView
from experiments.alfworld_kecrl_v4_formal import audit_payload, decode_key, validate_modules
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, InteractionLedger, Truth
from src.environments.alfworld_kecrl_adapter_v3 import encoded


class PlaceBackend:
    def __init__(self):
        self.commands = []

    def reset(self):
        return {"feedback": "Your task is to: put an apple on the countertop. You arrive at countertop 1. "
                            "On the countertop 1, you see nothing. You are carrying: an apple 1."}

    def step(self, command):
        self.commands.append(command)
        return {"feedback": "You move the apple 1 to the countertop 1."}, 1, True

    def close(self):
        pass


def load_config():
    return json.loads(CONFIG.read_bytes())


def test_all_eight_arms_order_axes_and_cpu_science():
    pins = load_config()
    seeds = [2026121101, 2026121102, 2026121103, 2026121104, 2026121105]
    matrix = custody.matrix(pins, seeds)
    assert set(pins["methods"]) == set(METHODS)
    assert {(row.split(":")[2], row.split(":")[0]) for row in matrix} == {
        (order, method) for order in ("default", "reverse") for method in METHODS}
    assert {row.split(":")[3] for row in matrix if row.startswith("Full:")} == {"0", "0.05", "0.1", "0.2"}
    assert sum(row.endswith(":closed_world") for row in matrix) == 20
    for n in (1, 4, 16, 20):
        indexed = {i: cell for k in range(n) for i, cell in zip(range(k, 115, n), custody.shard(matrix, n, k), strict=True)}
        assert encoded([indexed[i] for i in range(115)]) == encoded(matrix)
    for method in METHODS:
        arm = make_arm(method)
        arm.begin_task()
        assert arm.proposal([], None) is None
    assert pins["stage1"]["zero_shot"] is False
    assert pins["development_gate"]["full_min_success"] == 18
    assert pins["development_gate"]["full_max_unavailable"] == 6


def test_public_noise_view_never_supplies_a_clean_guard():
    detector = InstanceDetector()
    clean = detector.observe(PlaceBackend().reset()["feedback"])
    req = request("move", "countertop 1", obj="apple 1", detector=detector)
    opened = atom("Open", "countertop 1")
    assert clean.detect(opened) is Truth.FALSE
    unseen = atom("Toggled", "desklamp 1")
    tri = PlanningView(.20, 2, "case", False).observe(clean)
    binary = next(view for seed in range(100) if
                  (view := PlanningView(.20, seed, "case", True).observe(clean)).detect(opened) is Truth.TRUE)
    assert tri.detect(unseen) is Truth.UNKNOWN and binary.detect(unseen) is Truth.FALSE
    assert tri.text == binary.text and "carrying" not in tri.text
    backend, ledger = PlaceBackend(), InteractionLedger(6)
    adapter = ALFWorldAdapter(backend, ledger, role="development", kind="reuse", game="fixture", episode_limit=6)
    adapter.reset("case")
    mod = qualify(req.key, b"fixture", [(f, req.key, "success") for f in (1, 2, 3)])
    assert dispatch(adapter, detector, clean, req, mod, lambda *_: pytest.fail("clean guard bypassed"),
                    policy_obs=binary)[1] == "pre_guard"
    assert ledger.total == 0 and backend.commands == []


def test_cpu_runtime_and_landlock_allowlist(tmp_path, monkeypatch):
    for name, value in custody.CPU_ENV.items():
        monkeypatch.setenv(name, value)
    custody.cpu_only(1)
    assert torch.get_num_threads() == 1 and torch.version.cuda is None
    with pytest.raises(PermissionError):
        custody.cpu_only(2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(PermissionError):
        custody.cpu_only(1)
    seen = {}
    from experiments import alfworld_kecrl_v36_custody as lock
    def capture(readable, writable):
        seen.update(readable=readable, writable=writable)
    monkeypatch.setattr(lock, "landlock", capture)
    monkeypatch.setattr(lock, "runtime_imports", lambda _: None)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    artifact = tmp_path / "snapshot.json"
    custody.publish(artifact, {"test": True})
    custody.score_sandbox(tmp_path / "scratch", [artifact])
    assert artifact in seen["readable"] and artifact not in seen["writable"]
    assert not any("nvidia" in str(path) or path == Path("/dev") for path in seen["readable"] + seen["writable"])


def test_preparation_barrier_and_exclusive_cell_lock(tmp_path):
    identity = custody.scope("f" * 64, "b" * 64)
    seeds = list(range(5))
    with custody.exclusive(tmp_path / "prepare.lock"):
        with pytest.raises(BlockingIOError), custody.exclusive(tmp_path / "prepare.lock"):
            pass
    with pytest.raises(PermissionError, match="five seeds"):
        custody.preparation_barrier(tmp_path, seeds, identity)
    refs = {str(seed): "a" * 64 for seed in seeds}
    barrier = tmp_path / "prepare-seal.json"
    original = custody.publish(barrier, dict(identity=identity, seeds=refs))
    with pytest.raises(FileExistsError):
        custody.publish(barrier, {"partial": True})
    assert custody.sha(barrier) == original
    assert custody.preparation_barrier(tmp_path, seeds, identity) == refs
    sample = dict(seed=0, identity=identity, plan={}, records=[])
    expected = custody.prepared_science_sha(sample)
    assert custody.check_prepared(sample, 0, identity, expected) == sample
    with pytest.raises(PermissionError, match="frozen seed payload"):
        custody.check_prepared(dict(sample, records=["altered"]), 0, identity, expected)
    with custody.exclusive(tmp_path / "cell.lock"), pytest.raises(BlockingIOError), custody.exclusive(tmp_path / "cell.lock"):
        pass


def frozen_fixture():
    torch.random.default_generator.manual_seed(27)
    detector = InstanceDetector()
    obs = detector.observe(PlaceBackend().reset()["feedback"])
    req = request("move", "countertop 1", obj="apple 1", detector=detector, known={"countertop"})
    actions = choices(obs, req)
    assert len(actions) > 2
    model = BoundPolicy()
    fit = torch.optim.Adam(model.parameters(), lr=.02)
    for _ in range(5):
        fit.zero_grad()
        policy_loss(model, [Decision(obs, req, req.key.family, actions, actions.index(req.command), 1., True)]).backward()
        fit.step()
    assert model.select(obs, req, actions) == req.command
    weights = model.frozen()
    key, digest = req.key.label, sha256(weights).hexdigest()
    qualification = dict(key=key, slot="P0", contract=asdict(req.key), floors=[1, 2, 3],
                         games=["q1", "q2", "q3"], outcomes=["success"] * 3, registered=True, weight_sha256=digest)
    module = dict(contract=asdict(req.key), floors=[1, 2, 3], weights=b64encode(weights).decode(), weight_sha256=digest)
    result = dict(cell="Full:1:default:0:trivalent", method="Full", seed=1, fp_rate=0., detector="trivalent",
                  admissions=[qualification], modules={key: module}, arm_events=[{"op": "begin"}], journal=[],
                  snapshots=[dict(slot="P0", known=["countertop"], arm_cursor=1, modules={key: digest})],
                  native=dict(steps=dict.fromkeys(("training", "qualification", "reuse", "probe"), 0)),
                  common_preparation=dict(steps=dict.fromkeys(("training", "qualification", "reuse", "probe"), 0)))
    return result, key


def test_end_to_end_synthetic_readonly_permit_and_score(tmp_path, monkeypatch):
    run, key = frozen_fixture()
    cell = run["cell"]
    identity = custody.scope("f" * 64, "b" * 64)
    train_path = tmp_path / "train" / cell / "seal.json"
    pin = custody.publish(train_path, dict(stage="train", identity=identity, payload=run, seconds=1.))
    custody.publish(tmp_path / "train/shard-1-0.json", dict(identity=identity, assigned=[cell],
                    cells={cell: dict(sha256=pin, seconds=1.)}, exit_code=0, started=12., ended=14.))
    upstream_pin = custody.group_seal(tmp_path, "train", [cell], 1, identity)
    manifest = tmp_path / "synthetic-manifest.json"
    manifest_pin = custody.publish(manifest, dict(P0=[dict(game="synthetic-terminal")]))
    permit = tmp_path / "permit.json"
    value = dict(schema="alfworld-v4-stage2-permit", status="authorized", **identity,
                 stage1_seal_sha256=upstream_pin, manifest=str(manifest), manifest_sha256=manifest_pin)
    permit_pin = custody.publish(permit, value)
    # Fixture file is outside the final manifest namespace by design.
    monkeypatch.setattr(custody, "local_path", lambda path, _: Path(path))
    with pytest.raises(PermissionError):
        custody.verify_stage2(tmp_path, identity, [cell], "a" * 64, permit, permit_pin)
    upstream, path, expected = custody.verify_stage2(tmp_path, identity, [cell], upstream_pin, permit, permit_pin)
    scientific_input = custody.readonly(train_path, pin)["payload"]
    registered = validate_modules(scientific_input)
    assert registered[key].key == decode_key(scientific_input["modules"][key]["contract"])
    script = """
import json
import runpy
import sys
from pathlib import Path

fixture = runpy.run_path("tests/test_alfworld_kecrl_v4_formal.py")
from experiments.alfworld_kecrl_v4_custody import cpu_only, readonly, score_sandbox
from experiments.alfworld_kecrl_v4_formal import score_payload
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter

cpu_only(1)
source, seal, manifest, expected, scratch = sys.argv[1:]
source, manifest, scratch = map(Path, (source, manifest, scratch))
score_sandbox(scratch, [source, manifest])
def opening(row, ledger):
    return ALFWorldAdapter(fixture["PlaceBackend"](), ledger, role="final_test",
                           kind="reuse", episode_limit=60, game=row["game"])
print(json.dumps(score_payload(readonly(source, seal)["payload"], {}, readonly(manifest, expected), opening=opening)))
"""
    result = json.loads(subprocess.check_output([sys.executable, "-c", script, str(train_path), pin, str(path), expected,
                                                 str(tmp_path / "terminal-scratch")], text=True))
    assert result["metrics"]["Final Success"] == 1 and result["metrics"]["Online Retention"] == 1
    assert result["metrics"]["Forgetting"] == 0 and result["metrics"]["paired_success_lost"] == 0
    assert result["metrics"]["Total Interactions"] == 2 and custody.sha(train_path) == pin
    scored_identity = dict(**identity, stage1_seal_sha256=upstream_pin, permit_sha256=permit_pin)
    scored = tmp_path / "score" / cell / "seal.json"
    score_pin = custody.publish(scored, dict(stage="score", identity=scored_identity, payload=result, seconds=1.))
    custody.publish(tmp_path / "score/shard-1-0.json", dict(identity=scored_identity, assigned=[cell],
                    cells={cell: dict(sha256=score_pin, seconds=1.)}, exit_code=0, started=15., ended=16.))
    got = custody.group_seal(tmp_path, "score", [cell], 1, scored_identity, upstream=upstream)
    assert custody.readonly(tmp_path / "stage2-seal.json", got)["matrix_elapsed_sum_seconds"] == 2.
    train_path.chmod(0o644)
    train_path.write_bytes(train_path.read_bytes() + b" ")
    train_path.chmod(0o444)
    with pytest.raises(PermissionError, match="Stage 1 cell SHA"):
        custody.verify_stage2(tmp_path, identity, [cell], upstream_pin, permit, permit_pin)


def test_aborted_final_invocation_cannot_start_twice(tmp_path, monkeypatch):
    identity = custody.scope("f" * 64, "b" * 64)
    cell = "Full:1:default:0:trivalent"
    monkeypatch.setattr(supervisor, "supervised", lambda *_: (_ for _ in ()).throw(TimeoutError("watchdog")))
    with pytest.raises(TimeoutError):
        supervisor.run_cell(tmp_path, "score", cell, identity, 0., ())
    marker = tmp_path / "score" / cell / "final-evaluation-started.json"
    assert marker.is_file()
    pin = custody.sha(marker)
    with pytest.raises(PermissionError, match="already claimed"):
        supervisor.run_cell(tmp_path, "score", cell, identity, 0., ())
    assert custody.sha(marker) == pin


def test_reverse_cannot_accept_forward_snapshot():
    run, _ = frozen_fixture()
    run["order"] = "reverse"
    with pytest.raises(PermissionError, match="snapshot order"):
        audit_payload(run, {}, {"orders": {"reverse": ["P1", "P0"]}}, {}, {})


def test_supervisor_reserves_matrix_wall_time_and_kills_timed_out_process(tmp_path, monkeypatch):
    monkeypatch.setattr(supervisor, "MATRIX_SECONDS", 4799)
    with pytest.raises(PermissionError, match="elapsed budget"), supervisor.budget(tmp_path, "train", "cell"):
        pass
    with pytest.raises(TimeoutError, match="watchdog"):
        supervisor.supervised("train", tmp_path / "scratch", (), .001)


def test_real_landlock_denies_writing_a_sealed_input(tmp_path):
    source = tmp_path / "stage1.json"
    custody.publish(source, {"sealed": True})
    script = """
import sys
from pathlib import Path
from experiments.alfworld_kecrl_v4_custody import score_sandbox
src, scratch = map(Path, sys.argv[1:])
score_sandbox(scratch, [src])
assert src.read_bytes()
try:
    src.write_bytes(b'changed')
except PermissionError:
    pass
else:
    raise AssertionError('write escaped read-only sandbox')
"""
    subprocess.run([sys.executable, "-c", script, str(source), str(tmp_path / "scratch")], check=True)
