"""Controls and accounting for the Mars submission run."""

import pytest
from src.algorithms.mars_icml_v25 import ARMS, Selector, allocation, predictive_mi
from src.algorithms.mars_value_v24 import controller, ARMS as OLD
from experiments.mars_icml_v25 import seeds, GROUPS
from experiments.audit_mars_baselines_v24 import predictive_mi as reference


def situation(arm, qualified=False, rate=11):
    a = Selector(42, arm, rate)
    a.reset(5)
    a.walk.update(bank=False, floor=True)
    o = dict(
        pos=[0, 0],
        near=dict(right="bank", down="floor", left="edge", up="edge"),
        inventory=dict(food=9, drink=9, energy=9),
        objects={},
        facing="right",
        here="floor",
    )
    if qualified:
        a.evidence.add(1, "do", "bank", (5, 1, 0), {"wood": 0}, "probe")
        s = a.skills.instantiate("bank", "contact")
        for j, kind in enumerate(("practice", "check", "check")):
            a.skills.record(
                dict(
                    tile="bank",
                    family="contact",
                    dst=[1, j, 0],
                    kind=kind,
                    program=s.frozen or s.order[0],
                ),
                True,
            )
    return a, o


@pytest.mark.parametrize("arm", ARMS)
def test_care_budget(arm):
    a, o = situation(arm)
    assert len(a.choose(o, 1)["actions"]) == 1
    o["inventory"]["energy"] = 0
    assert a.choose(o, 12) == dict(kind="care", actions=["sleep"])
    assert not a.evidence.history


def test_grid_and_ban():
    with pytest.raises(ValueError):
        Selector(12, "rate")
    for arm in ("rate_0", "no_use"):
        a, o = situation(arm, True)
        assert a.choose(o, 8)["kind"] == "walk"
        assert a.skills.trials["bank", "contact"].module
        assert any(k[0] == "reuse" for k in a.menu["hard"])
    a, o = situation("joint", True)
    assert a.choose(o, 8)["kind"] == "reuse"


def test_controls():
    for arm in (
        "count_base",
        "reuse",
        "information",
        "count_joint",
        "joint",
        "random",
        "no_contact",
        "no_propulsion",
    ):
        a, o = situation(arm)
        a.evidence.add(1, "do", "bank", (2, 1, 0), {"wood": 0}, "probe")
        a.choose(o, 24)
        hard = a.menu["hard"]
        p = [row for row in hard if row[0] == "practice"]
        assert len(p) == (
            0 if arm in ("count_base", "reuse") else 1 if arm.startswith("no_") else 2
        )
        expected = 0.32 * (
            0.5 if arm in ("count_base", "information", "count_joint") else 4 / 9
        )
        assert hard[0][3] == pytest.approx(expected)
        if arm == "random":
            assert a.menu["keep"] == list(range(len(hard)))
            assert any(row[3] < 0 for row in p)


@pytest.mark.parametrize("arm", OLD)
def test_compatible(arm):
    a, o = situation(arm)
    b = controller(42, arm)
    b.reset(5)
    b.walk.update(a.walk)
    assert a.choose(o, 24) == b.choose(o, 24)


def test_projects():
    p = dict(x=[("a", 1, 0.2, 4), ("b", 4, 0.3, 4)], y=[("a", 1, 0.8, 1)])
    assert allocation(p, 8) == ()
    assert allocation(p, 18) == (("x", "a", 1), ("y", "a", 1))
    assert allocation(p, 27) == (("x", "b", 4), ("y", "a", 1))
    for n in range(20):
        for h in range(n + 1):
            assert predictive_mi(n, h) == pytest.approx(reference(n, h))


def test_latent_seeds():
    vals = set()
    for stage, (roots, steps, reps) in GROUPS.items():
        for i in range(roots):
            for panel, indices in [
                (False, range(steps)),
                (True, [100 * r + k for r in range(reps) for k in range(20)]),
            ]:
                for j in indices:
                    w = seeds(stage, i, j, panel)[0]
                    physical = hash((w, 1)) % (2**31 - 1)
                    assert physical not in vals
                    vals.add(physical)
