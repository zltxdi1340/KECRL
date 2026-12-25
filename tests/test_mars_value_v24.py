from copy import deepcopy
import pytest
from src.algorithms.mars_value_v24 import controller
from experiments.mars_value_v24 import seeds, holm, cycles


def situation(arm="joint", qualified=True):
    a = controller(42, arm)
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
    a.evidence.add(1, "do", "bank", (5, 1, 0), {"wood": 0}, "probe")
    if qualified:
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
        assert s.module
    return a, o


def learn(a, tiles):
    for z in tiles:
        for k in ("do", "move"):
            for i in range(24):
                a.evidence.add(
                    i, k, z, (0, i, 0), {"wood" if k == "do" else "reach": 0}, "probe"
                )


def test_same_module_stop_and_resume():
    a, o = situation()
    a.raw[(2, 0)] = "rare"
    assert deepcopy(a).choose(o, 8)["kind"] == "reuse"
    learn(a, ("bank", "floor", "rare"))
    assert deepcopy(a).choose(o, 8)["kind"] == "walk"
    a.raw[(1, 1)] = "new"
    d = a.choose(o, 8)
    assert d["kind"] == "reuse" and d["values"][0]["question"] == "new"
    assert d["outside"] > d["values"][0]["frontier"] * 0.16
    assert a.choose(o, 1)["kind"] != "reuse"


def test_masked_geometry_and_no_fictional_evidence():
    a, o = situation("geometry")
    learn(a, ("bank", "floor"))
    before = deepcopy(a.evidence.history)
    assert a.choose(o, 8)["kind"] == "reuse"
    assert a.evidence.history == before
    a.reset(6)
    assert not a.raw and not a.visits and a.skills.trials["bank", "contact"].module
    assert a.evidence.history == before


def test_same_frontier_different_practice_choice():
    a, o = situation(qualified=False)
    for i in (2,):
        a.raw[i, 0] = "bank"
        a.seen["bank"].add((i, 0))
    assert deepcopy(a).choose(o, 30)["kind"] == "practice"
    learn(a, ("bank", "floor"))
    assert a.choose(o, 30)["kind"] == "walk"


def test_spent_site_and_common_care():
    a, o = situation()
    a.reset(7)
    for k in ("move", "do"):
        a.evidence.add(1, k, "rock", (7, 2, 0), {"reach": 0}, "walk")
    assert a.residual("rock", (2, 0)) == 0 and a.residual("rock", (2, 1)) > 0
    o["inventory"]["energy"] = 0
    assert a.choose(o, 8) == dict(kind="care", actions=["sleep"])
    assert not a.beyond


def test_identity_and_stats():
    assert (
        len(
            {
                seeds(stage, i, j, p)[0]
                for stage in ("smoke", "batch")
                for i in range(1 if stage == "smoke" else 16)
                for j in (0, 319, 9999)
                for p in (False, True)
            }
        )
        == 102
    )
    with pytest.raises(AssertionError):
        seeds("batch", 16, 0)
    assert holm({"a": 0.02, "b": 0.03}) == {"a": 0.04, "b": 0.04}
    assert not cycles([])["counts"]
