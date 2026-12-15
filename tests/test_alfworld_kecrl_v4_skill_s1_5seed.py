"""Regression checks for the isolated five-seed skill-efficiency supplement."""

from dataclasses import replace

import pytest
import torch

from experiments import alfworld_kecrl_v4_skill_s1_5seed as runner
from experiments.alfworld_kecrl_skills_v1 import Decision
from experiments.alfworld_kecrl_v4_control import InstanceDetector, choices, request
from experiments.alfworld_kecrl_v4_driver import BoundPolicy, Example
from experiments.alfworld_kecrl_v4_skill_s1_stats import exhaustive_test


def fixture():
    obs = InstanceDetector().observe("You arrive at drawer 1. The drawer 1 is closed.")
    req = request("go", "cabinet 1")
    actions = choices(obs, req)
    rec = Decision(obs, req, req.key.family, actions, actions.index(req.command), 1., True)
    train = Example("train-example", 27, (), "go", "cabinet 1")
    return runner.Trial(0, ("go", "cabinet"), req.key, train, rec,
                        tuple(replace(train, floor=floor, game=f"qual-{floor}") for floor in (22,24,25)),
                        tuple((replace(train, floor=5, game=f"query-{i}"), rec) for i in (1,2)))


def test_fold_roles_and_independent_qualification_floors():
    trial = fixture()
    assert runner.validate_folds([trial]) == {"train":[27], "qualification":[22,24,25], "query":[5]}
    with pytest.raises(PermissionError, match="disjoint"):
        runner.validate_folds([replace(trial, train=replace(trial.train, floor=5))])
    repeated = list(trial.qualification)
    repeated[1] = replace(repeated[1], floor=22)
    with pytest.raises(PermissionError, match="three floors"):
        runner.validate_folds([replace(trial, qualification=tuple(repeated))])
    with pytest.raises(PermissionError, match="disjoint"):
        runner.validate_folds([replace(trial, train=replace(trial.train, game=trial.qualification[0].game))])


@pytest.mark.parametrize("policy", runner.POLICIES.values())
def test_zero_source_version_identical_and_target_budget_aligned(policy):
    trial = fixture()
    lessons = [(i, trial.lesson) for i in (0,4,8)]
    family = trial.key.family
    cold, cold_updates = runner.snapshot_candidates(123, policy, family, False, lessons)
    evolved, evolved_updates = runner.snapshot_candidates(123, policy, family, True, lessons)
    assert cold[0] == evolved[0] and cold[4] == evolved[4]
    assert all(tuple(snapshots) == runner.GRID for _,snapshots in evolved.values())
    assert evolved[8][0] == 1 and cold[8][0] == 0 and evolved[8][1][0] != cold[8][1][0]
    assert cold_updates["target"] == evolved_updates["target"] == len(lessons)*max(runner.GRID)
    assert cold_updates["source"] == 0 and evolved_updates["source"] == 2


def test_evaluation_cannot_feed_gradient_or_modify_future_snapshots(monkeypatch):
    trial = fixture()
    lessons = [(i, trial.lesson) for i in (0,1,2)]
    family = trial.key.family
    trained, updates = runner.snapshot_candidates(321, BoundPolicy, family, True, lessons)
    observed = []

    def qualification(_, key, actor, examples, ledger):
        observed.append(actor.frozen())
        with torch.no_grad():
            for parameter in actor.parameters():
                assert not parameter.requires_grad and parameter.grad is None
                parameter.zero_()
        # Contradictory invented outcomes and arbitrary action logits never enter the training inputs.
        return None, [(case.floor, key, "failure") for case in examples]

    monkeypatch.setattr(runner, "qualify_cases", qualification)
    with monkeypatch.context() as scoped:
        scoped.setattr(BoundPolicy, "select", lambda *args: "wrong")
        records = runner.evaluate_candidates(None, BoundPolicy, [trial], trained, None)
    assert all(not row["qualified"] and row["query_hits"] == 0 for row in records)
    assert len(observed) == len(runner.GRID)
    repeated, repeated_updates = runner.snapshot_candidates(321, BoundPolicy, family, True, lessons)
    assert repeated == trained and repeated_updates == updates


def test_exact_bootstrap_and_sign_flip():
    signed = exhaustive_test([1,2,3,4,5])
    assert signed["mean"] == 3 and signed["bootstrap_draws"] == 3125 and signed["sign_flips"] == 32
    assert signed["ci95"] == [1.8,4.2] and signed["exact_p"] == .0625
    same = exhaustive_test([0,0,0,0,0])
    assert same["ci95"] == [0.,0.] and same["exact_p"] == 1.
