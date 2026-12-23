"""Synthetic receipts only. No native launch, corpus reads or historical scores."""
from collections import Counter
from hashlib import sha256
import json

import pytest

from experiments import icml_dev_review_v2 as review
from experiments import icml_probe_dev_v2 as probes
from experiments import icml_bridge_dev_v2 as bridge


def test_probe_partitions():
    seeds, geometries = set(), set()
    for root, scenes, requests in probes.schedule((probes.DEV, *review.B_ROOTS), 13):
        assert len(requests) == 78 and len(scenes) == 39
        assert Counter(q["mechanism"] for q in requests) == {
            "wrong_threshold": 13, "pickaxe": 26, "stone": 39}
        for s in scenes:
            assert s["seed"] not in seeds
            seeds.add(s["seed"])
            key = probes.geometry_fingerprint(s["room"])
            assert key not in geometries
            geometries.add(key)
    assert len(geometries) == 49 * 39
    assert probes.PROBE_CAP == 1560
    assert len(probes.inputs()[1]) == 6


def test_reserve_disjoint_and_support_only():
    groups = bridge.roster(probes.DEV, 920000000, "dev-b2")
    assert len(groups["fallback"]) == 48
    assert sum(map(len, groups.values())) == 440
    for field in ("scene_id", "seed", "family"):
        review.check_roles({key: [r[field] for r in rows] for key, rows in groups.items()})
    with pytest.raises(ValueError, match="support only"):
        bridge.support_start(groups["fallback"][0], None, None, None, {}, 12)


@pytest.mark.parametrize("fault", ["missing", "repeat", "order", "action", "role", "seed", "charge"])
def test_physical_events(fault):
    role = bridge.p.SUPPORT
    trial = dict(role=role, scene_id="dev", trace=[dict(action="left")])
    ops = ["trial", "construct", "reset", "rebuild", "step"] + ["update"] * 48
    events = []
    for i, op in enumerate(ops, 1):
        row = dict(sequence=i, role=role, scene="9" if op == "update" else "dev", kind=op)
        if op == "step":
            row["action"] = "left"
        events.extend(dict(row, event=status) for status in ("begin", "finish"))
    totals = Counter((role, op) for op in ops)
    fits = [dict(seed=9)]
    bridge.validate_events(events, totals, [trial], fits)
    if fault == "missing":
        events.pop()
    elif fault == "repeat":
        events.extend(events[-2:])
    elif fault == "order":
        for i in range(2):
            events[i]["kind"], events[2+i]["kind"] = "construct", "trial"
    elif fault == "action":
        trial["trace"][0]["action"] = "right"
    elif fault == "role":
        for event in events[-2:]:
            event["role"] = bridge.p.QUALIFICATION
    elif fault == "seed":
        fits[0]["seed"] = 10
    else:
        totals[role, "step"] += 1
    with pytest.raises(ValueError):
        bridge.validate_events(events, totals, [trial], fits)


def test_dry_design_rejects_release_and_collisions():
    roots = {str(r): dict(probe=f"{r:064x}", nonterminal=f"{r+1000:064x}") for r in review.B_ROOTS}
    probe = dict(role="design_only", executable=False, steps_cap=1560,
                 roots={k: v["probe"] for k, v in roots.items()})
    plan = dict(schema="icml-b-v2-candidate", stage="design_only", executable=False, frozen=False,
                probes_per_root=78, composition_count=0, checks_per_root=416, probe_cap=1560,
                arm_caps={"C": 6648, "D": 7224}, roots=roots)
    assert review.review_design(plan, probe)["step_cap"] == 665856
    for change in (dict(executable=True), dict(frozen=True), dict(composition_count=24), dict(probe_cap=1200)):
        with pytest.raises(ValueError):
            review.review_design(dict(plan, **change), probe)
    first, other, *_ = roots.values()
    first["nonterminal"] = other["nonterminal"]
    with pytest.raises(ValueError, match="duplicate"):
        review.review_design(plan, probe)


@pytest.fixture
def alf(monkeypatch):
    seeds = list(range(2026121912, 2026121916))
    paths = [f"train/task-{floor}/trial{i}/game.tw-pddl"
             for i, floor in enumerate((411, 412, 412, 418, 422, 426, 407, 405))]
    bindings = {p: f"{i:064x}" for i, p in enumerate(paths)}
    monkeypatch.setattr(review, "BINDINGS", sha256(json.dumps(bindings, sort_keys=True).encode()).hexdigest())
    steps = dict(reuse=0, qualification=1, training=2, probe=3)
    prep = dict(steps=steps, total=6, limit=12000, resets=dict(final_test=0))
    lines = [dict(stage="development-v2.1", seeds=seeds, probe=[True, True],
                  adam_lr=.003, bindings=bindings, preparation=prep)]
    for seed in seeds:
        for i, arm in enumerate(review.A_ARMS):
            evolve, knowledge = i // 2, i % 2
            gates = {}
            for name in review.GATES:
                passed = name != "move/fixed_surface" or bool(evolve)
                gates[name] = dict(coverage=3, passed=passed, sha="a"*64 if passed else None)
            skill = dict(gates=gates, version=evolve,
                         updates=dict(source=evolve, source_gradients=evolve*2, target=48))
            scores = []
            for floor, game in zip((407, 405), paths[-2:], strict=True):
                success = arm == "Full" and floor == 407
                trace = dict(steps=4, trace_sha256="f"*64,
                             milestones=["native_task_complete"] if success else [])
                scores.append(dict(floor=floor, game=game, trace=trace, success=success,
                                   blocked=int(arm == "S-only" and floor == 407), charged=4))
            lines.append(dict(seed=seed, arm=arm, scores=scores, skill=skill, qualification_charge=9,
                              withdrawn=["countertop"] if knowledge else []))
    lines.append(dict(physical=dict(prep, steps=dict(steps, reuse=128, qualification=73), total=206), seconds=1))
    return lines


def test_alf_shared_prefix_and_contrasts(alf):
    result = review.review_alf(alf)
    assert result["joint_seeds"] == 4 and result["contrasts"] == [.5]*4
    assert result["physical"]["total"] == 206
    assert result["wins"] == {"Static": 0, "K-only": 0, "S-only": 0, "Full": 4}


@pytest.mark.parametrize("fault", ["alias", "gate", "score", "moved", "cost", "final", "repeat"])
def test_alf_rejects_drift(alf, fault):
    if fault == "alias":
        data = alf[0]["bindings"]
        first, last = list(data)[::7]
        data[last] = data[first]
    elif fault == "gate":
        alf[2]["skill"]["gates"].pop("go/navigable")
    elif fault == "score":
        alf[4]["scores"][0]["success"] = False
    elif fault == "moved":
        alf[1]["scores"][0]["game"] = alf[1]["scores"][1]["game"]
    elif fault == "cost":
        alf[-1]["physical"]["total"] += 1
    elif fault == "final":
        alf[-1]["physical"]["resets"]["final_test"] = 1
    else:
        alf.insert(1, alf[1])
    with pytest.raises(ValueError):
        review.review_alf(alf)


def test_probe_budget_matches_existing_rule():
    from src.knowledge.statistics_v2 import AtomicPropositionV2
    config = probes.k.statistics(probes.PROBE_CAP)
    proposition = AtomicPropositionV2("threshold", config["alpha_0"], config["beta_0"])
    for n in range(1, probes.REPS + 1):
        decision = proposition.update(1, config["n_min"], config["tau_confirm"],
                                      config["tau_reject"], config["confidence"])
        assert (decision["status"] == "confirmed") == (n == 13)
    assert 5 * probes.REPS * probes.k.MAX_STEPS > 1200


def test_fallback_charged_even_when_reuse_fails():
    phases = {name: [dict(scene_id=f"{name}/{i}", trace=[0]*length) for i in range(48)]
              for name, length in (("reuse", 12), ("fallback", 7))}
    phases["composition"] = [dict(success=False, trace=[0]*24) for _ in range(24)]
    costs = dict(probe=104, reuse=576, fallback=336, composition=576)
    summary = dict(total=sum(costs.values()), wins=0, channels=costs, extended=False, updates=48)
    unit = dict(stages=phases, fits={"wood_refill": {}}, assessments={"reuse": dict(status="failed")},
                summary=summary)
    assert review.bridge_cost(unit, 104)["total"] == 1592
    summary["total"] -= 576
    with pytest.raises(ValueError, match="charge mismatch"):
        review.bridge_cost(unit, 104)
    phases["fallback"][0]["scene_id"] = "reuse/0"
    with pytest.raises(ValueError, match="duplicate"):
        review.bridge_cost(unit, 104)
