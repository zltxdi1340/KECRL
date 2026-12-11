"""Release gates alongside the unchanged v3.5 production regression file."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments import alfworld_kecrl_v36_custody as custody
from experiments import alfworld_kecrl_v36_production as production
from experiments import alfworld_kecrl_v36_scorer as scorer
from experiments import alfworld_kecrl_v36_supervisor as supervisor
from experiments.alfworld_kecrl_baselines_v1 import make_arm
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_v1_evaluator import verify_freeze
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, InteractionLedger


class Backend:
    def __init__(self, feedback):
        self.feedback = feedback
        self.actions = []

    def reset(self):
        return {"feedback": "You arrive at countertop 1. You are carrying: an apple 1. Your task is to: put an apple in countertop."}

    def step(self, command):
        self.actions.append(command)
        return {"feedback": self.feedback}, 1, True


def exercise(backend, modules):
    planner = BackwardPlanner()
    planner.surfaces = frozenset()
    ledger = InteractionLedger(8)
    adapter = ALFWorldAdapter(backend, ledger, role="development", kind="reuse", episode_limit=8, game="synthetic")
    return production.frozen_episode(adapter, "evaluation", 2, planner, make_arm("Full"), modules, None), ledger


@pytest.fixture
def qualified(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy

    path = tmp_path / "weights.pt"
    path.write_bytes(b"fake immutable model")
    path.chmod(0o444)
    monkeypatch.setattr(production, "local_path", lambda path, _: Path(path))

    class Model:
        def eval(self):
            return self

        def requires_grad_(self, flag):
            assert flag is False
            return self

        def act(self, obs, target, family):
            return ("move apple 1 to countertop 1",), 0

    monkeypatch.setattr(CommandPolicy, "from_frozen", lambda data, _: Model())
    near = dict(name="At", args=["$r"], value=True)
    contract = dict(applicability_scope={"receptacle_class": "countertop"},
                    start_capabilities=[near, dict(name="Holding", args=["$o"], value=True)],
                    hold_capabilities=[near], declared_output_capabilities=[dict(name="In", args=["$o", "$r"], value=True)])
    module = "module:v35:0:TransferObject:1"
    return {module: dict(module=module, family="TransferObject", contract=contract, artifact=str(path),
                         sha256=sha256(path.read_bytes()).hexdigest())}


def test_empty_and_incompatible_module_libraries_execute_nothing(qualified):
    for modules in ({}, {key: {**value, "family": "NavigateTo"} for key, value in qualified.items()}):
        declared_success = Backend("You move the apple 1 to the countertop 1.")
        result, ledger = exercise(declared_success, modules)
        assert result == ("unavailable", []) and ledger.total == 0 and declared_success.actions == []


@pytest.mark.parametrize(("feedback", "hold", "outcome"), [
    ("You move the apple 1 to the countertop 1.", True, "success"),
    ("You arrive at microwave 1. The microwave 1 is closed.", False, "failure"),
    ("Unsupported feedback.", None, "failure"),
])
def test_native_success_cannot_overrule_false_or_unknown_hold(qualified, feedback, hold, outcome):
    backend = Backend(feedback)
    result, ledger = exercise(backend, qualified)
    assert result == (outcome, list(qualified))
    assert len(backend.actions) == 1
    step = ledger.events[-1]
    assert step["reward"] == 1 and step["qualified_execution"]["actual_hold"] == [hold]
    audit = production.audited_reuse_events(ledger.events, modules=qualified)
    assert audit[-1]["reward"] == int(outcome == "success")


def test_raw_reuse_step_without_module_receipt_is_rejected():
    events = [dict(event="reset", kind="reuse"), dict(event="step", episode=0, reward=1, terminated=True)]
    with pytest.raises(PermissionError, match="not backed"):
        production.audited_reuse_events(events)


@pytest.mark.parametrize("extra", [{"final_test": []}, {"sealed_final_manifest": {"path": "forbidden"}},
                                    {"runs": {"key": {"training": [{"game": "valid_unseen/not-opened"}]}}}])
def test_stage1_rejects_final_metadata_before_schema_or_slot_access(monkeypatch, extra):
    monkeypatch.setattr(custody, "verify_freeze", lambda *_: {})
    monkeypatch.setattr(custody, "pinned_json", lambda *_: extra)
    with pytest.raises(PermissionError, match="final-test reference"):
        custody.stage1_binding("configs/alfworld_stage1_test.json", "a" * 64, "b" * 64)


def test_stage1_requires_manifest_absent(monkeypatch, tmp_path):
    release = tmp_path / "private-release.json"
    release.write_text("sentinel only")
    monkeypatch.setattr(custody, "FINAL_RELEASE", release)
    monkeypatch.setattr(custody, "local_path", lambda path, _: path)
    with pytest.raises(PermissionError, match="released"):
        custody.require_unreleased()


def test_stage1_rows_reject_untyped_extra_payload():
    slot = dict(training=[dict(game="train/placeholder", sha256="a" * 64, attachment="opaque")],
                qualification={}, probe=[], reuse=[])
    with pytest.raises(PermissionError, match="unexpected payload"):
        custody._stage1_rows({"synthetic": slot})


def test_supervisor_emits_one_readonly_stage1_seal_after_all_cells(monkeypatch, tmp_path):
    root = tmp_path / "cell"
    root.mkdir()
    destination = tmp_path / "stage1-seal.json"
    config = dict(matrix=[dict(method="Full", order="default", fp_rate=0, detector="trivalent")],
                  protocol=dict(seeds=[1]))
    monkeypatch.setattr(supervisor, "STAGE1_SEAL", destination)
    monkeypatch.setattr(supervisor, "run_directory", lambda _: root)
    monkeypatch.setattr(supervisor, "local_path", lambda path, _: path)
    monkeypatch.setattr(supervisor, "require_unreleased", lambda: None)
    monkeypatch.setattr(supervisor, "inspect_run", lambda *_: dict(snapshots_sha256="c" * 64,
                                                                knowledge_sha256="d" * 64, module_sha256={}))
    assert supervisor.seal_stage1(config, {}, "a" * 64, "b" * 64) is None and not destination.exists()
    journal = root / "training-seal.json"
    journal.write_text("{}")
    journal.chmod(0o444)
    pin = supervisor.seal_stage1(config, {}, "a" * 64, "b" * 64)
    assert pin == sha256(destination.read_bytes()).hexdigest() and destination.stat().st_mode & 0o222 == 0
    row = next(iter(json.loads(destination.read_bytes())["runs"].values()))
    assert set(row) == {"path", "sha256", "snapshots_sha256", "knowledge_sha256", "module_sha256"}
    with pytest.raises(PermissionError, match="already sealed"):
        supervisor.seal_stage1(config, {}, "a" * 64, "b" * 64)


def test_stage2_rejects_unbound_or_tampered_stage1_sha(monkeypatch, tmp_path):
    permit = dict(schema="alfworld-v36-stage2-permit", status="authorized", freeze_sha256="a" * 64,
                  stage1_binding_sha256="b" * 64, stage1_seal_sha256="c" * 64,
                  final_manifest=dict(path=str(custody.FINAL_RELEASE), sha256="d" * 64))
    accessed = []

    def read(path, _):
        accessed.append(path.name)
        return permit

    monkeypatch.setattr(custody, "pinned_json", read)
    with pytest.raises(PermissionError, match="exact Stage 1 seal"):
        scorer.verified_inputs({}, {}, "", "a" * 64, "b" * 64, "0" * 64, "configs/alfworld_stage2_permit.json", "e" * 64)
    stage1 = tmp_path / "stage1-seal.json"
    stage1.write_text("{}")
    monkeypatch.setattr(scorer, "STAGE1_SEAL", stage1)
    monkeypatch.setattr(scorer, "local_path", lambda path, _: path)
    with pytest.raises(PermissionError, match="independent pin"):
        scorer.verified_inputs({}, {}, "", "a" * 64, "b" * 64, "c" * 64, "configs/alfworld_stage2_permit.json", "e" * 64)
    assert accessed == ["alfworld_stage2_permit.json"] * 2


def test_kernel_custody_denies_unreleased_bytes_and_passes_to_worker(tmp_path):
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    (allowed / "input").write_text("public")
    (tmp_path / "unreleased").write_text("custody sentinel, not ALFWorld data")
    script = """
import os, sys
from pathlib import Path
from experiments.alfworld_kecrl_v36_custody import landlock
root = Path(sys.argv[1])
landlock([root / 'allowed'])
assert (root / 'allowed/input').read_text() == 'public'
for path, mode in ((root / 'unreleased', 'r'), (root / 'allowed/input', 'w')):
    try:
        path.open(mode).close()
    except PermissionError:
        pass
    else:
        raise AssertionError('kernel boundary failed')
child = os.fork()
if child == 0:
    try:
        (root / 'unreleased').read_bytes()
    except PermissionError:
        os._exit(0)
    os._exit(1)
assert os.waitpid(child, 0)[1] == 0
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=15)


def test_native_spawn_runs_with_only_train_tree_and_restricted_imports(tmp_path):
    from importlib.util import find_spec

    if not all(find_spec(package) for package in ("alfworld", "fast_downward")):
        pytest.skip("native ALFWorld installation required")
    script = """
import json, os, sys
from pathlib import Path
from experiments.alfworld_kecrl_v3_production import ROOT, PARENT, Rollouts
from experiments.alfworld_kecrl_v1_smoke import PROBE_GAME
from experiments.alfworld_kecrl_v36_custody import INSTALL, landlock, runtime_imports
scratch = Path(sys.argv[1])
os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch))
protocol = json.loads(PARENT.read_bytes())["protocol"]
runtime_imports(scratch)
allowed = [ROOT / "src", ROOT / "experiments", INSTALL / ".venv", INSTALL / "data/json_2.1.1/train",
           Path("/usr"), Path("/etc"), Path("/proc"), Path("/sys"), Path("/dev/urandom"), Path("/dev/random")]
landlock(allowed, [scratch, INSTALL / "cache", Path("/dev/shm"), Path("/dev/null")])
with Rollouts(protocol, 1, 0, protocol["seeds"][0]) as pool:
    result = pool.request("reset", [(0, (PROBE_GAME, "custody-test"))])[0]
    assert "Your task is to:" in result.text
    event, counters = pool.request("step", [(0, "go to microwave 1")])[0]
    assert event.observation.turn == 1 and counters[1] == 0
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=30)


def test_v35_remains_independently_verifiable():
    path = Path("configs/alfworld_kecrl_v1_formal_freeze_v35_2026-12-12.json")
    verify_freeze(path, "3634b9efc19ec748ed5784ffae53a391071103913c2e16100fbfd4fe0b70f09d")
