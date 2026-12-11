from importlib.util import find_spec
import json
from pathlib import Path
import signal
import subprocess

import pytest

from experiments import alfworld_kecrl_v3_production as production
from experiments import alfworld_kecrl_v3_scorer as scorer
from experiments import alfworld_kecrl_v3_supervisor as supervisor
from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, Truth


@pytest.fixture
def config():
    return json.loads(production.PARENT.read_bytes())


def test_eight_arms_follow_one_entry_and_accept_all_frozen_axes(config, monkeypatch):
    pytest.importorskip("torch")
    from experiments import alfworld_kecrl_skills_v1 as skills

    monkeypatch.setattr(skills, "compute_device", lambda requested: requested)
    monkeypatch.setattr(supervisor, "require_supervisor", lambda workers: supervisor.worker_limit(workers))
    manifest = {"same paired data": []}
    monkeypatch.setattr(production, "load_binding",
                        lambda *_: (config, {"runs": dict.fromkeys(production.cells(config), manifest)}))
    calls = []
    monkeypatch.setattr(production, "run_training", lambda *args, **kwargs: calls.append((args, kwargs)))
    seed = config["protocol"]["seeds"][-1]
    for method in production.METHODS:
        production.run(method, seed, "reverse", 0., "binding.json", detector="trivalent",
                       binding_sha="a" * 64, freeze_sha="b" * 64, workers=2, directory="a")
    for rate in (.05, .10, .20):
        production.run("Full", seed, "default", rate, "binding.json", detector="closed_world",
                       binding_sha="a" * 64, freeze_sha="b" * 64, workers=2, directory="a")
    assert {args[1] for args, _ in calls[:8]} == set(production.METHODS)
    assert all(args[0] is config["protocol"] and args[-1] is manifest and args[2] == seed for args, _ in calls)
    assert set(args[4] for args, _ in calls) == {0., .05, .10, .20}
    assert all(kwargs["workers"] == 2 and "development_limit" not in kwargs for _, kwargs in calls)
    assert len(production.cells(config)) == 115


def test_binding_rejects_unpaired_inputs(config, monkeypatch):
    authorized = dict(schema="alfworld-v35-central-binding", status="authorized", freeze_sha256="a" * 64,
                      sealed_final_manifest={"path": "opaque-and-never-opened.json", "sha256": "f" * 64},
                      runs={key: {"P0": []} for key in production.cells(config)})
    monkeypatch.setattr(production, "verify_freeze", lambda *_: config)
    monkeypatch.setattr(production, "pinned_json", lambda *_: authorized)
    production.load_binding("configs/alfworld_central.json", "b" * 64, "a" * 64)
    key = production.cell_key("Full", config["protocol"]["seeds"][0], "default", .20, "closed_world")
    authorized["runs"][key] = {"P0": [1]}
    with pytest.raises(PermissionError, match="identical"):
        production.load_binding("configs/alfworld_central.json", "b" * 64, "a" * 64)


def test_online_probe_updates_v2_and_restores_verified_receipts(config, monkeypatch):
    from test_alfworld_kecrl_v1 import PREFIX, factory, game

    protocol = config["protocol"]
    monkeypatch.setattr(production, "game_path", lambda *_: None)
    protocol["knowledge"]["statistics"].update(n_min=1, confidence=.5, tau_reject=.55, tau_confirm=.8)
    floor = protocol["corpus"]["floorplans"]["knowledge_acquisition"][0]
    rows = [dict(game=game(floor), sha256="a" * 64, prefix=PREFIX, object_id="apple 1",
                 appliance="microwave 1", action="heat")]
    banks = production.make_banks(protocol, True, "a" * 64)
    planner = production.BackwardPlanner(banks)
    ledger, telemetry = InteractionLedger(20), []
    production.probes(protocol, factory(ledger), ledger, rows, planner, production.make_arm("Full"),
                      "microwave", telemetry, [], consumed=set())
    assert ledger.total == 14 and telemetry[0]["witness"] and not telemetry[0]["development"]
    saved = {scope: bank.evolution.to_dict() for scope, bank in banks.items()}
    assert saved["microwave"]["propositions"]["open_necessary"]["status"] == "rejected"
    restored = production.make_banks(protocol, True, "a" * 64, saved)
    assert restored["microwave"].evolution.to_dict() == saved["microwave"]


def test_central_qualification_recipes_register_only_frozen_bytes(config, monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy
    from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter
    from test_alfworld_kecrl_v1 import INTRO, PREFIX, VALID, TextBackend, game

    protocol = config["protocol"]
    monkeypatch.setattr(production, "game_path", lambda *_: None)
    ledger = InteractionLedger(180)
    contract = dict(prefix=PREFIX, start=[["At", ["microwave 1"], True], ["Holding", ["apple 1"], True]],
                    hold=[["At", ["microwave 1"], True], ["Holding", ["apple 1"], True]],
                    target=["Heated", ["apple 1"]], command="heat apple 1 with microwave 1",
                    bindings={"$o": "apple 1", "$r": "microwave 1"}, scope={"appliance_class": "microwave"})
    cases = [dict(game=game(floor), recipe=contract, sha256="a" * 64) for floor in (2, 16, 23)]

    class Policy:
        def eval(self):
            return self

        def requires_grad_(self, flag):
            assert flag is False
            return self

        def act(self, obs, goal, family):
            assert goal.name == "Heated" and family == "TransformObject"
            return (contract["command"],), 0

    def opening(path, role, kind):
        return ALFWorldAdapter(TextBackend(INTRO, VALID), ledger, role=role, kind=kind, episode_limit=60, game=path)

    monkeypatch.setattr(CommandPolicy, "from_frozen", lambda *_: Policy())
    learner = CommandPolicy()
    entry = production.qualify(protocol, opening, ledger, tmp_path, 0, "TransformObject", cases, learner, 0)
    artifact = Path(entry["artifact"])
    assert artifact.read_bytes() == learner.frozen() and artifact.stat().st_mode & 0o222 == 0
    assert ledger.total == 15
    assert [event["outcome"] for event in ledger.events if event["event"] == "qualification_outcome"] == ["success"] * 3


def test_native_online_worker_removes_text_and_applies_fp(config):
    if not all(find_spec(package) for package in ("alfworld", "fast_downward")):
        pytest.skip("native ALFWorld installation required")
    from experiments.alfworld_kecrl_v1_smoke import PROBE_GAME

    measured = []
    for rate in (0., .20):
        with production.Rollouts(config["protocol"], 2, rate, 2026121102) as worker:
            result, paired = worker.request("reset", [(0, (PROBE_GAME, "paired-fp")), (1, (PROBE_GAME, "paired-fp"))])
            assert "Your task is to:" in result.text and "You are in the middle" not in result.text
            assert result == paired and len({process.pid for _, process in worker.channels}) == 2
            first, second = worker.request("step", [(0, "go to microwave 1"), (1, "go to microwave 1")])
            assert first == second
            record, counts = first
            assert "You arrive" not in record.observation.text and counts[0] > 0
            measured.append(counts[1])
    assert measured[0] == 0 < measured[1]


def test_closed_world_changes_negative_guard_used_by_online_planner():
    microwave = Atom("At", ("microwave 1",))
    obs = production.PublicObservation("Your task is to: heat some apple and put it in countertop.", 0,
                                      ((microwave, Truth.TRUE),))
    truth = production.Controller(obs, production.BackwardPlanner(), production.make_arm("Full"))
    binary = production.Controller(obs, production.BackwardPlanner(binary=True), production.make_arm("Full"))
    assert truth.choose(obs) is None
    assert binary.choose(obs).command == "open microwave 1"


def test_scorer_never_opens_final_manifest_before_all_seals(monkeypatch, config):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(scorer, "load_binding", lambda *_: (config, {"sealed_final_manifest": {
        "path": "configs/alfworld_sealed.json", "sha256": "a" * 64,
    }}))
    opened = []

    def read(path, _):
        opened.append(Path(path).name)
        return {}

    monkeypatch.setattr(scorer, "pinned_json", read)
    with pytest.raises(PermissionError, match="every authorized run"):
        scorer.sealed_inputs("binding", "a", "b", "configs/alfworld_seal_index.json", "c")
    assert opened == ["alfworld_seal_index.json"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", production.GPU1)
    with pytest.raises(PermissionError, match="CPU-only"):
        scorer.sealed_inputs("binding", "a", "b", "configs/alfworld_seal_index.json", "c")
    with pytest.raises(PermissionError, match="outside"):
        production.local_path("/data/forbidden", ("configs",))


def test_final_journal_recomputes_pair_coverage_and_combined_budget():
    ledger = InteractionLedger(7200)
    rows = {f"slot-{slot}": [dict(game=f"synthetic-{slot}-{episode}") for episode in range(5)]
            for slot in range(12)}
    scores = []
    for task, group in rows.items():
        for stage in ("online", "final"):
            for row in group:
                episode = ledger.reset("final_test", game=row["game"], kind="reuse", key=stage)
                ledger.charge("reuse", episode)
                ledger.events[-1].update(reward=1, terminated=True, truncated=False)
                scores.append(("final_test", row["game"], task, stage, "success"))
    training = InteractionLedger(48000)
    training.charge("training")
    seal = {"ledger": training.snapshot()}
    assert scorer.audit_final_journal(seal, ledger, rows, scores)["total"] == 121
    with pytest.raises(PermissionError, match="bound native"):
        scorer.audit_final_journal(seal, ledger, rows, [*scores[:-1], scores[0]])


def test_wall_clock_caps_survive_restart_and_track_resumes(tmp_path):
    clock = supervisor.WallClock(tmp_path / "wall.json", {"freeze": "pin"})
    reservation = clock.reserve("one")
    assert reservation == 4800
    clock.settle("one", reservation, 100.)
    clock = supervisor.WallClock(clock.path, {"freeze": "pin"})
    assert clock.reserve("one") == 4700
    with pytest.raises(TimeoutError):
        clock.reserve("one")
    clock.runs = {str(index): 4800 for index in range(119)}
    clock.runs["partial"] = 4793
    assert clock.reserve("last") == 7
    assert sum(clock.runs.values()) == 160 * 3600
    with pytest.raises(TimeoutError):
        clock.reserve("next")


def test_watchdog_kills_process_group_at_deadline(monkeypatch):
    sent = []
    monkeypatch.setattr(supervisor.os, "killpg", lambda pid, sig: sent.append((pid, sig)))

    class Child:
        pid = 123

        def wait(self, timeout=None):
            if timeout is not None:
                assert timeout == 4800
                raise subprocess.TimeoutExpired("training", timeout)
            return -9

    with pytest.raises(TimeoutError, match="entire process group"):
        supervisor.watchdog(Child(), 4800)
    assert sent == [(123, signal.SIGKILL)]
    with pytest.raises(PermissionError):
        supervisor.worker_limit(33)


def test_only_complete_checkpoint_resumes_and_inflight_archives(tmp_path):
    binding = {"seed": 4}
    checkpoint = SlotCheckpoint(tmp_path, binding)
    checkpoint.start(0, {"training": 21})
    checkpoint.seal({"slots": 1, "events": [{"event": "snapshot"}]})
    assert supervisor.check_boundary(tmp_path, binding)["slots"] == 1
    with pytest.raises(PermissionError, match="binding"):
        supervisor.check_boundary(tmp_path, {"seed": 5})
    checkpoint.start(1, {"training": 21})
    archive = supervisor.quarantine(tmp_path)
    assert archive.read_bytes() == checkpoint.pending.read_bytes()
    with pytest.raises(PermissionError, match="partial slot"):
        supervisor.check_boundary(tmp_path, binding)
