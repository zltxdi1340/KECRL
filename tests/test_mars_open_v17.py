import pytest
from src.algorithms.mars_open_v17 import Explorer, offers
from src.skills.mars_open_v17 import Skills


def view(tile):
    return dict(
        pos=[0, 0],
        near=dict(right=tile, left="edge", down="edge", up="edge"),
        here="land",
        inventory={},
        facing="right",
        dead=False,
    )


@pytest.mark.parametrize("tile", ["water", "fog", "tree"])
def test_gap_requires_evidence(tile):
    agent = Explorer(32, "multi")
    obs = view(tile)
    d = agent.decide(obs, 240)
    assert d["kind"] == "walk"
    agent.update(d, [dict(action="move_right", after=obs)])
    assert agent.decide(obs, 239)["kind"] == "wait"
    agent.seen[tile].update({(1, 1), (1, 2)})
    assert agent.decide(obs, 8)["kind"] == "wait"
    d = agent.decide(obs, 230)
    assert d["kind"] == "practice" and d["n"] > 1 and d["gap"] == 3


def test_opportunity_cost():
    def action(arm):
        agent = Explorer(31, arm)
        agent.walk["fog"] = False
        agent.walk["land"] = True
        obs = view("fog")
        obs["near"]["left"] = "land"
        agent.seen["fog"].update({(1, 1), (1, 2)})
        return agent.decide(obs, 200)["kind"]

    assert action("multi") == "practice"
    assert action("one") == action("no_gain") == "walk"
    assert list(offers(4, 3, 4, 14, "multi"))[-1]["q"] == pytest.approx(2 / 7)


def test_freeze_and_gate():
    skills = Skills(1, True)
    s = skills.instantiate("ice", "propulsion")

    def step(kind, x, ok=True):
        return skills.record(
            dict(
                tile="ice",
                family="propulsion",
                kind=kind,
                program=s.frozen or s.order[0],
                dst=[x, 0],
            ),
            ok,
        )

    step("practice", 0)
    with pytest.raises(AssertionError):
        step("check", 0)
    step("check", 1, False)
    assert not s.frozen and not s.module
    step("practice", 2)
    step("check", 3)
    with pytest.raises(AssertionError):
        step("check", 3)
    assert not s.module
    assert step("check", 4) == s.module.module_id
    step("reuse", 5)


def test_native():
    assert list(Skills(1, False).libraries) == ["contact"]
