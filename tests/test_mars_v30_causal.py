"""Invariants for the read-only skill audit and the external no-use treatment."""

import pytest
from experiments import mars_v30_causal as c
from experiments import analyze_mars_v30_causal as stats


def obs(x, material="grass"):
    return dict(
        pos=[x, 0],
        near=dict(right=material, left="grass", up="grass", down="grass"),
        here="grass",
    )


def record(kind, x, material="grass"):
    return dict(
        d=dict(kind=kind, dst=[0, x, 0], family="propulsion", tile="water"),
        menu=dict(keep=[0], hard=[[kind]]),
        events=[dict(after=obs(x, material))],
        result=dict(success=True),
    )


def document(actions):
    return dict(
        offset=0,
        initial=obs(0),
        j=0,
        steps=len(actions),
        seeds=[1, 2, 3],
        map_sha="map",
        records=actions,
        evidence=[],
    )


def test_seed_separation():
    world = {
        c.seeds(s, i, j)[0]
        for s in ("online", "panel")
        for i in range(48)
        for j in (0, 319, 4199)
    }
    assert len(world) == 288 and min(world) > 2133999999
    assert (
        c.execute.__code__ is c.dev.execute.__code__
        and c.dev.execute.__globals__["seeds"] is c.dev.seeds
    )
    with pytest.raises(AssertionError):
        c.seeds("panel", 48, 0)


def test_prefix_requires_all_choices_except_mask():
    a = document([record("walk", 1), record("reuse", 2)])
    b = document([record("walk", 1), record("reuse", 2)])
    assert c.anchor([a]) == 1
    b["records"][1]["menu"]["keep"] = []
    assert c.prefix([a], 1) == c.prefix([b], 1)
    b["records"][1]["menu"]["hard"] = []
    assert c.prefix([a], 1) != c.prefix([b], 1)
    b["records"][1]["menu"]["hard"] = [["reuse"]]
    b["records"][0]["events"][0]["after"] = obs(2)
    assert c.prefix([a], 1) != c.prefix([b], 1)


@pytest.mark.parametrize(
    "arm,expected",
    [("skip", ["joint", "no_use", "joint"]), ("off", ["joint", "no_use", "no_use"])],
)
def test_duration(arm, expected):
    class Stub:
        rule = "joint"

        def choose(self, o, left):
            return {"kind": self.rule}

    a = Stub()
    c.intervene(a, 1, arm)
    values = []
    for i in range(3):
        a.steps = i
        values.append(a.choose(None, 1)["kind"])
        assert a.rule == "joint"
    assert values == expected


def test_new_coordinates_are_not_new_questions_and_after_stops():
    a = document(
        [record("reuse", 1, "iron"), record("walk", 2), record("reuse", 3)]
        + [record("walk", 4)] * 51
    )
    bt = {
        1: [([0, 1, 0], "a", True, 0.01, "reuse")],
        2: [([0, 2, 0], "b", True, 0.01, "walk"), ([0, 0, 0], "c", True, 0.02, "walk")],
        54: [([0, 4, 0], "d", False, 0.01, "walk")],
    }
    x, y = stats.follow([a], bt)
    assert x["materials"] == ["iron"] and x["immediate_first"] == ["a"]
    assert x["after"] == 1 and x["updates"] == 2 and x["site_updates"] == 1
    assert x["site_first"] == [[2, "b", "walk"]]
    assert y["after"] == 50 and y["updates"] == 0


def test_loss_telescope_and_fixed_horizon():
    p = [
        dict(kind="move", tile=str(k), field="reach", y=1)
        for k in range(20)
        for _ in range(4)
    ]
    l = document([record("walk", 1), record("walk", 2)])
    l["evidence"] = [
        [1, "move", "0", "reach", 1, "walk", [0, 1, 0]],
        [2, "move", "0", "reach", 1, "walk", [0, 2, 0]],
    ]
    met, first, bt = stats.trace([l], p)
    assert met["first_walk"] == 1 and met["n_walk"] == 2 and len(first) == 1
    assert met["end"] == pytest.approx((19 * 0.25 + 0.25**2) / 20)
    assert stats.window([l], bt, 0, 1)["questions"] == 1
    w = stats.window([l], bt, 1, 1)
    assert (
        w["positions"] == 1
        and w["questions"] == 0
        and w["brier"] == pytest.approx(met["end"])
    )
    with pytest.raises(ValueError):
        stats.window([l], bt, 0, 3)


def test_costs_include_failures_and_reject_premature_calls():
    from experiments.mars_v30_skill_costs import ledger, summarize

    actions = [
        record(k, i) for i, k in enumerate(("practice", "check", "check", "reuse"))
    ]
    with pytest.raises(AssertionError):
        ledger([document(actions)])
    actions[2]["result"]["registered"] = "qualified"
    used = ledger([document(actions)])
    pending = ledger([document(actions[:3])])
    failed = ledger([document(actions[:1])])
    groups = summarize([used, pending, failed])
    assert [groups[k]["projects"] for k in ("called", "unused", "unqualified")] == [
        1,
        1,
        1,
    ]
    assert groups["total"]["practice"] == 3 and groups["total"]["check"] == 4
