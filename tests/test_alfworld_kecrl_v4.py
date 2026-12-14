"""CPU-only option, qualification, native completion, and custody regressions."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments import alfworld_kecrl_v38_supervisor as devices
from experiments.alfworld_kecrl_planner_v1 import TaskGoal
from experiments.alfworld_kecrl_v4_control import InstanceDetector, atom, choices, dispatch, qualify, request, route
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v4_driver import BoundPolicy, check_ledger, discover, open_public, plan_development, prepare_case, prepared_precondition
from experiments.alfworld_kecrl_v4_skill_probe import NaturalTokenPolicy, protocol as skill_probe_protocol
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, InteractionLedger, Truth


class Backend:
    def __init__(self, feedback):
        self.feedback, self.actions = feedback, []

    def reset(self):
        return {"feedback": "You arrive at countertop 1. On the countertop 1, you see nothing. You are carrying: an apple 1."}

    def step(self, command):
        self.actions.append(command)
        return {"feedback": self.feedback}, 1, True


def fixture(feedback):
    backend = Backend(feedback)
    ledger = InteractionLedger(12)
    adapter = ALFWorldAdapter(backend, ledger, role="development", kind="reuse", episode_limit=12, game="test")
    detector = InstanceDetector()
    obs = detector.observe(adapter.reset("test").text)
    req = request("move", "countertop 1", obj="apple 1", detector=detector, known={"countertop"})
    return backend, ledger, adapter, detector, obs, req


def test_unavailable_and_wrong_bound_actor_cost_zero():
    backend, ledger, adapter, detector, obs, req = fixture("You move the apple 1 to the countertop 1.")
    assert dispatch(adapter, detector, obs, req, None, lambda *_: pytest.fail("unqualified"))[1] == "unavailable"
    with pytest.raises(ValueError, match="three independent"):
        qualify(req.key, b"weights", [(5, req.key, "success")] * 3)
    module = qualify(req.key, b"weights", [(f, req.key, "success") for f in (5, 22, 24)])
    assert dispatch(adapter, detector, obs, req, module, lambda *_: "move apple 1 to countertop 2")[1] == "binding_rejected"
    assert not backend.actions and check_ledger(ledger)["total"] == 0


def test_policy_uses_real_multiple_choices_and_original_prior_is_enforced(monkeypatch):
    _, ledger, adapter, detector, obs, req = fixture("You move the apple 1 to the countertop 1.")
    model = BoundPolicy()
    monkeypatch.setattr(model, "logits", lambda obs, req, family, actions: torch.tensor([int(a == "look") for a in actions]))
    space = choices(obs, req)
    assert {"look", "inventory", "open countertop 1", "move apple 1 to countertop 1"} <= set(space)
    assert model.select(obs, req, space) == "look"
    module = qualify(req.key, b"weights", [(f, req.key, "success") for f in (5, 22, 24)])
    guarded = request("move", "countertop 1", obj="apple 1", detector=detector)
    assert guarded.key == req.key
    assert dispatch(adapter, detector, obs, guarded, module, model.select)[1] == "pre_guard"
    assert ledger.total == 0
    assert dispatch(adapter, detector, obs, req, module, lambda *_: req.command)[1] == "success"
    assert check_ledger(ledger)["total"] == 1


@pytest.mark.parametrize("feedback,observed", [("You arrive at cabinet 1. The cabinet 1 is closed.", False),
                                               ("Unsupported feedback.", None)])
def test_post_hold_false_or_unknown_beats_native_reward(feedback, observed):
    _, ledger, adapter, detector, obs, req = fixture(feedback)
    module = qualify(req.key, b"weights", [(f, req.key, "success") for f in (5, 22, 24)])
    _, outcome, native = dispatch(adapter, detector, obs, req, module, lambda *_: req.command)
    assert outcome == "hold_unverified" and native.reward == 1
    assert ledger.events[-1]["v4_execution"]["actual_hold"] == [observed]
    assert check_ledger(ledger)["total"] == 1


def test_surface_narrative_and_thermal_guard_are_instance_specific():
    detector = InstanceDetector()
    detector.observe("You arrive at cabinet 13. On the cabinet 13, you see a bowl 2.")
    assert detector.scope("cabinet 13") == "fixed_surface"
    assert request("open", "cabinet 13", detector=detector) is None
    detector.observe("You arrive at fridge 1. The fridge 1 is closed.")
    warm = request("cool", "fridge 1", obj="bowl 2", detector=detector, known={"fridge"})
    prior = request("cool", "fridge 1", obj="bowl 2", detector=detector)
    assert warm.key == prior.key and set(prior.start) - set(warm.start) == {(atom("Open", "fridge 1"), Truth.TRUE)}


def test_native_move_and_light_complete_via_bound_requests():
    protocol = json.loads(Path("configs/alfworld_kecrl_v1_formal_freeze_v38_2026-12-13.json").read_bytes())["protocol"]
    data = json.loads(Path("results/alfworld-kecrl-v1/v37-stage1-prepared-inputs.json").read_bytes())
    game = data["seeds"]["2026121101"]["L0"]["reuse"][0]["game"]
    ledger = InteractionLedger(40)
    for mode in ("move", "use"):
        adapter = open_public(protocol, ledger, game, "development", "training")
        detector = InstanceDetector()
        try:
            obs = detector.observe(adapter.reset(mode).text)
            prefix = ["go to bed 1", "take pillow 1 from bed 1"]
            if mode == "use":
                prefix += ["go to dresser 1"]
            for command in prefix:
                step = adapter.step(command)
                assert not step.terminated
                obs = detector.observe(step.observation.text, command)
            req = request(mode, "dresser 1" if mode == "use" else "bed 1", obj="pillow 1", lamp="desklamp 1", detector=detector)
            assert prepared_precondition(obs, req, mode == "use")
            if mode == "use":
                assert obs.detect(req.target) is Truth.UNKNOWN and not prepared_precondition(obs, req, False)
            after, outcome, step = dispatch(adapter, detector, obs, req, SimpleNamespace(key=req.key),
                                            lambda _, req, __: req.command, require_native=mode == "use")
            assert outcome == "success" and after.detect(req.target) is Truth.TRUE
            if mode == "use":
                assert step.terminated and step.reward == 1
        finally:
            adapter.close()
    assert check_ledger(ledger)["total"] == 7


def test_development_plan_uses_three_disjoint_public_folds():
    cfg = json.loads(Path("configs/alfworld_kecrl_v4_protocol.json").read_bytes())
    parent = json.loads(Path(cfg["parent_freeze"]).read_bytes())["protocol"]
    protocol, plan = plan_development(parent, cfg["development_gate"])
    split = split_for(protocol)
    observed = {role: set() for role in ("training", "qualification", "evaluation")}
    for roles in plan.values():
        for name, rows in roles.items():
            for row in rows:
                assert split.validate(row["game"], "qualification" if name == "qualification" else "development") == row["floor"]
                observed[name].add(row["floor"])
    assert sum(len(roles["evaluation"]) for roles in plan.values()) == 24
    assert len(set.union(*observed.values())) == sum(map(len, observed.values()))
    assert [sum(row["prior_subset"] for row in plan[slot]["evaluation"]) for slot in ("P0", "P1")] == [2, 1]


def test_bound_features_are_role_relative_and_keep_multiple_verbs():
    def instance(obj, loc):
        detector = InstanceDetector()
        obs = detector.observe(f"You arrive at {loc}. On the {loc}, you see nothing. You are carrying: a {obj}.")
        req = request("move", loc, obj=obj, detector=detector)
        candidates = (req.command, f"take {obj} from {loc}", f"close {loc}", "look", "inventory")
        return BoundPolicy.features(obs, req, req.key.family, candidates)

    first = instance("pencil 1", "bed 1")
    second = instance("egg 3", "sidetable 2")
    assert torch.equal(first, second)
    assert first.unique(dim=0).size(0) == 5


def test_skill_probe_features_do_not_encode_request_action_alignment():
    _, _, _, detector, obs, move = fixture("unused")
    take = request("take", "countertop 1", obj="apple 1", detector=detector)
    actions = choices(obs, move)
    move_features = NaturalTokenPolicy.features(obs, move, move.key.family, actions)
    take_features = NaturalTokenPolicy.features(obs, take, take.key.family, actions)
    assert torch.equal(move_features[:, 144:], take_features[:, 144:])
    assert not torch.equal(move_features[:, 80:144], take_features[:, 80:144])
    assert move_features[:, 144:].unique(dim=0).size(0) == len(actions)
    assert skill_probe_protocol("3A")["budget"] == {"train_per_slot": 1, "adapt_updates": 4}
    assert skill_probe_protocol("3B")["budget"] == {}


def test_shared_exploration_prefers_exposed_places_without_opening_unknown_instances():
    detector = InstanceDetector()
    obs = detector.observe("You are in the middle of a room. Looking quickly around you, you see a cabinet 1, a countertop 1, and a drawer 1.")
    _, explore = route(TaskGoal("apple", "sidetable"), obs, detector, frozenset())
    assert [r.command for r in explore] == ["go to countertop 1", "go to cabinet 1", "go to drawer 1"]
    assert request("open", "cabinet 1", detector=detector) is None


def test_return_to_public_origin_covers_both_placement_types_on_three_floors():
    cfg = json.loads(Path("configs/alfworld_kecrl_v4_protocol.json").read_bytes())
    parent = json.loads(Path(cfg["parent_freeze"]).read_bytes())["protocol"]
    protocol, plan = plan_development(parent, cfg["development_gate"])
    ledger = InteractionLedger(300)
    native = {"fixed_surface": [], "openable_container": []}
    public_cases = [*plan["L0"]["qualification"], plan["W0"]["qualification"][0]]
    for row in public_cases:
        recipes = discover(protocol, row, ledger, "qualification", "qualification")
        for case in recipes:
            if case.operation != "move":
                continue
            assert case.prefix[-1] == f"take {case.obj} from {case.r}"
            state = prepare_case(protocol, case, ledger, "qualification", "qualification")
            assert state is not None
            adapter, detector, obs, req = state
            try:
                if req.key.scope not in native:
                    continue
                _, outcome, _ = dispatch(adapter, detector, obs, req, SimpleNamespace(key=req.key),
                                         lambda view, key, allowed: key.command)
                assert outcome == "success"
                native[req.key.scope].append(case.floor)
            finally:
                adapter.close()
    assert {216, 218, 303} <= set(native["fixed_surface"])
    assert {216, 218, 22} <= set(native["openable_container"])


@pytest.mark.parametrize("free,allowed", [(4096, True), (4095, False)])
def test_original_v38_headroom_admission_and_process_log(monkeypatch, capsys, free, allowed):
    gpu = devices.GPU1
    monkeypatch.setattr(devices, "gpu_snapshot", lambda _: dict(gpu_uuid=gpu, memory_free_mib=free, processes=[{"pid": "44"}]))
    if allowed:
        assert devices.admit_gpu(gpu, "v4-test")["memory_free_mib"] == free
    else:
        with pytest.raises(PermissionError, match="4096 MiB"):
            devices.admit_gpu(gpu, "v4-test")
    assert json.loads(capsys.readouterr().out)["processes"] == [{"pid": "44"}]
