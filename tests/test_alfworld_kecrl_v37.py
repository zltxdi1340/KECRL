"""Versioned checks for Stage 1 preparation and the fixed-surface refutation."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from experiments import alfworld_kecrl_v37_custody as custody
from experiments import alfworld_kecrl_v37_production as production
from experiments import alfworld_kecrl_v37_stage1_recipes as recipes
from experiments import alfworld_kecrl_v37_supervisor as supervisor
from experiments import alfworld_kecrl_v37_surface as surface
from experiments.alfworld_kecrl_baselines_v1 import make_arm
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_v1_evaluator import digest, verify_freeze
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, Atom, InteractionLedger, PublicDetector, Truth
from src.environments.alfworld_kecrl_adapter_v37 import CleanPublicDetector


@pytest.fixture(scope="module")
def parent():
    return verify_freeze(recipes.PARENT, recipes.PARENT_SHA)


class SurfaceBackend:
    def __init__(self, *, fixed_succeeds=True):
        self.fixed_succeeds = fixed_succeeds

    def reset(self):
        return {"feedback": "You are in the middle of a room. Looking quickly around you, you see a cabinet 1 and a countertop 1."}

    def close(self):
        pass

    def step(self, command):
        replies = {"go to countertop 1": "You arrive at countertop 1. On the countertop 1, you see nothing.",
                   "go to cabinet 1": "You arrive at cabinet 1. The cabinet 1 is closed.",
                   "open cabinet 1": "You open the cabinet 1. In it, you see an apple 1.",
                   "take apple 1 from cabinet 1": "You pick up the apple 1 from the cabinet 1.",
                   "move apple 1 to cabinet 1": "You move the apple 1 to the cabinet 1.",
                   "move apple 1 to countertop 1": ("You move the apple 1 to the countertop 1."
                                                      if self.fixed_succeeds else "Nothing happens.")}
        return {"feedback": replies[command]}, 0, False


def test_surface_evidence_is_scoped_positive_and_replayable(parent):
    protocol = parent["protocol"]
    source = recipes.roster()[str(protocol["seeds"][0])]
    game = next(row["game"] for slot in source.values() for row in slot["acquisition_candidate_paths"])
    ledger = InteractionLedger(60)
    row = dict(game=game, prefix=["go to cabinet 1", "open cabinet 1", "take apple 1 from cabinet 1"],
               object_id="apple 1", surface="countertop 1", control="cabinet 1", action="move")

    def opening(game, role, kind):
        return ALFWorldAdapter(SurfaceBackend(fixed_succeeds=works), ledger, role=role, kind=kind, episode_limit=30, game=game)

    active = production.surface_banks(protocol, "Full", "a" * 64)
    assert all(production.surface_banks(protocol, arm, "a" * 64) for arm in ("K-only", "Causal HRL"))
    assert not any(production.surface_banks(protocol, arm, "a" * 64) for arm in ("Static", "S-only"))
    planner = BackwardPlanner()
    view = PublicDetector().observe("You arrive at countertop 1. On the countertop 1, you see nothing. You are carrying: an apple 1.")
    goal = Atom("In", ("apple 1", "countertop 1"))
    assert not planner.chain(goal, view)
    works = False
    receipt = active["countertop"].run(protocol, opening, ledger, row)
    assert receipt["control"] and not receipt["witness"] and not active["countertop"].released()
    with pytest.raises(PermissionError, match="cross-surface"):
        active["sidetable"].run(protocol, opening, ledger, row)
    with pytest.raises(PermissionError, match="scopes"):
        active["countertop"].run(protocol, opening, ledger, {**row, "control": "microwave 1"})
    works = True
    receipt = active["countertop"].run(protocol, opening, ledger, row)
    assert receipt["witness"] and ledger.total == 2 * surface.cost_bound(row)
    assert not active["countertop"].evolution.confirmed_mechanism_ids()
    restored = production.surface_banks(protocol, "Full", "a" * 64,
                                        {kind: bank.evolution.to_dict() for kind, bank in active.items()})
    production.refresh(planner, restored)
    assert planner.chain(goal, view) == ("move apple 1 to countertop 1",)
    assert planner.surfaces == {"sidetable"}


def test_empty_library_and_clean_after_step_gate():
    from experiments.alfworld_kecrl_v36_production import frozen_episode

    backend = SurfaceBackend()
    ledger = InteractionLedger(12)
    adapter = ALFWorldAdapter(backend, ledger, role="development", kind="reuse", episode_limit=12, game="synthetic")
    backend.reset = lambda: {"feedback": "You arrive at countertop 1. You are carrying: an apple 1. Your task is to: put an apple in countertop."}
    backend.step = lambda _: pytest.fail("no qualified weights")
    assert production.frozen_episode(adapter, "v37-regression", 2, BackwardPlanner(), make_arm("Full"), {}, "cpu") == ("unavailable", [])
    assert ledger.total == 0 and production.frozen_v36 is frozen_episode


@pytest.mark.parametrize("feedback,observed", [("You arrive at cabinet 1. The cabinet 1 is closed.", False),
                                              ("Unsupported feedback.", None)])
def test_v37_rejects_native_reward_when_clean_hold_is_not_true(tmp_path, monkeypatch, feedback, observed):
    from experiments import alfworld_kecrl_v36_production as base
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy

    class Model:
        def eval(self):
            return self

        def requires_grad_(self, flag):
            assert flag is False
            return self

        def act(self, obs, goal, family):
            return ("move apple 1 to countertop 1",), 0

    path = tmp_path / "qualified.pt"
    path.write_bytes(b"frozen diagnostic controller")
    path.chmod(0o444)
    monkeypatch.setattr(base, "local_path", lambda path, _: Path(path))
    monkeypatch.setattr(CommandPolicy, "from_frozen", lambda *_: Model())
    at, held, placed = (dict(name=name, args=args, value=True) for name, args in
                        (("At", ["$r"]), ("Holding", ["$o"]), ("In", ["$o", "$r"])))
    contract = dict(applicability_scope={"receptacle_class": "countertop"}, start_capabilities=[at, held],
                    hold_capabilities=[at], declared_output_capabilities=[placed])
    module = "module:v37:0:TransferObject:1"
    library = {module: dict(module=module, artifact=str(path), sha256=digest(path), family="TransferObject", contract=contract)}
    planner = BackwardPlanner()
    planner.surfaces = {"sidetable"}
    ledger = InteractionLedger(8)
    backend = SurfaceBackend()
    backend.reset = lambda: {"feedback": "You arrive at countertop 1. You are carrying: an apple 1. Your task is to: put an apple in countertop."}
    backend.step = lambda _: ({"feedback": feedback}, 1, True)
    adapter = ALFWorldAdapter(backend, ledger, role="development", kind="reuse", episode_limit=8, game="synthetic")
    assert production.frozen_episode(adapter, "v37-hold", 2, planner, make_arm("Full"), library, "cpu") == ("failure", [module])
    assert ledger.total == 1 and ledger.events[-1]["qualified_execution"]["actual_hold"] == [observed]


def test_clean_detector_accepts_only_explicit_native_normal_description():
    detector = CleanPublicDetector()
    target = Atom("Heated", ("cup 1",))
    assert detector.observe("An ordinary cup 1.", "examine cup 1").detect(target) is Truth.UNKNOWN
    assert detector.observe("This is a normal cup 1. In it, you see nothing.", "examine cup 1").detect(target) is Truth.FALSE
    assert detector.observe("You heat the cup 1 using the microwave 1.", "heat cup 1 with microwave 1").detect(target) is Truth.TRUE


def test_v37_stage2_rejects_mismatched_seal_before_manifest(monkeypatch):
    prior = dict(schema="alfworld-v37-stage2-permit", status="authorized", freeze_sha256="a" * 64,
                 stage1_binding_sha256="b" * 64, stage1_seal_sha256="c" * 64,
                 final_manifest=dict(path=str(custody.FINAL_RELEASE), sha256="e" * 64))
    requested = []
    monkeypatch.setattr(custody, "local_path", lambda path, _: Path(path))

    def read(path, _):
        requested.append(path.name)
        return prior

    monkeypatch.setattr(custody, "pinned_json", read)
    with pytest.raises(PermissionError, match="exact v3.7"):
        custody.stage2_permit("permit.json", "f" * 64, "a" * 64, "b" * 64, "d" * 64)
    assert requested == ["permit.json"]


def test_all_paired_stage1_keys_match_the_versioned_input(parent, monkeypatch):
    prepared = json.loads(recipes.PREPARED.read_bytes())
    assert recipes.PREPARED.stat().st_mode & 0o222 == 0
    assert digest(recipes.ROSTER) == recipes.ROSTER_SHA
    runs = custody.validate_prepared(parent, prepared)
    assert len(runs) == 115
    for seed in parent["protocol"]["seeds"]:
        paired = [slot for key, slot in runs.items() if key.split(":")[1] == str(seed)]
        assert len(paired) == 23 and all(slot == paired[0] for slot in paired)
    contaminated = {**prepared, "nested": [{"value": "v37-custody/reference"}]}
    with pytest.raises(PermissionError, match="final-test reference"):
        custody.validate_prepared(parent, contaminated)
    assert prepared["counts"]["qualification_paths"] == 180
    assert prepared["counts"]["heat_cool_paths"] == 260
    prepared_sha = digest(recipes.PREPARED)
    candidate_sha = "a" * 64
    configuration = {**parent, "prepared_inputs_sha256": prepared_sha}
    envelope = dict(schema="alfworld-v37-stage1-binding", status="authorized", freeze_sha256=candidate_sha,
                    prepared_sha256=prepared_sha, runs=runs)
    monkeypatch.setattr(custody, "verify_freeze", lambda path, sha: configuration if sha == candidate_sha else None)
    monkeypatch.setattr(custody, "local_path", lambda path, _: Path(path))
    read = custody.pinned_json
    monkeypatch.setattr(custody, "pinned_json", lambda path, sha: envelope if path.name == "test-binding.json" else read(path, sha))
    assert custody.stage1_binding("test-binding.json", "b" * 64, candidate_sha) == (configuration, envelope)
    first_key = next(iter(runs))
    envelope["runs"] = {**runs, first_key: {}}
    with pytest.raises(PermissionError, match="exact paired"):
        custody.stage1_binding("test-binding.json", "b" * 64, candidate_sha)


def test_watchdogs_and_landlock_are_the_versioned_hard_gates(tmp_path):
    from experiments import alfworld_kecrl_v3_supervisor as base

    assert supervisor.WallClock is base.WallClock and supervisor.watchdog is base.watchdog
    assert (base.RUN_SECONDS, base.MATRIX_SECONDS) == (4800, 576000)
    script = """
from pathlib import Path
from experiments import alfworld_kecrl_v37_custody as c
import subprocess, sys
folder = Path(sys.argv[1]); train = folder/'train'; withheld = folder/'withheld'
train.mkdir(); withheld.mkdir()
(train/'public').write_text('permitted'); (withheld/'private').write_text('opaque')
c.landlock([train, Path('/usr'), Path('/etc')], [])
assert (train/'public').read_text() == 'permitted'
try:
    (withheld/'private').read_bytes()
except PermissionError:
    pass
else:
    raise AssertionError('unreleased bytes are readable')
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True, timeout=10)


def test_gpu_idle_guard_queries_only_gpu1(monkeypatch):
    def occupied(args, *, text):
        assert args[args.index("-i") + 1] == supervisor.GPU1 and text
        return "135\n"

    monkeypatch.setattr(supervisor.subprocess, "check_output", occupied)
    with pytest.raises(PermissionError, match="occupied"):
        supervisor.require_gpu_idle()
