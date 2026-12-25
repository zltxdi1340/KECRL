import pytest
from src.algorithms.mars_recheck_v29 import Recheck, Exposure
from src.environments.mars_open_v17 import DIRECTIONS


def view(z="mystery"):
    return dict(
        pos=[0, 0],
        inventory=dict(food=9, drink=9, energy=9, health=9),
        near={d: z if d == "right" else "grass" for d in DIRECTIONS},
        facing="right",
        here="grass",
        objects={},
        dead=False,
        sleeping=False,
    )


def agent():
    a = Recheck(34, "cold", {}, {})
    a.reset(0)
    return a


def step(a, o, dead=False):
    a.update(
        o, dict(kind="walk"), [dict(request="move_right", after=dict(o, dead=dead))]
    )


def test_no_return_no_unknown_bonus():
    a = agent()
    o = view()
    step(a, o, True)
    a.reset(1)
    choice = a.choose(o, 300)
    assert "mystery" not in a.walk
    assert choice["actions"][0] != "move_right"
    assert all(s <= 0 for k, d, _, s in a.menu["hard"] if k == "walk" and d == "right")
    assert a.exposures["mystery"].risk == 1


def test_spent_site_and_indirect_exposure():
    a = agent()
    o = view()
    for _ in range(2):
        step(a, o)
    assert (
        a.exposures["mystery"].attempts == 2
        and a.evidence.count["move", "mystery", "reach"] == 1
    )
    a.choose(o, 300)
    assert not any(k == "walk" and d == "right" for k, d, _, _ in a.menu["hard"])
    a.reset(1)
    a.choose(o, 300)
    assert [
        s for k, d, _, s in a.menu["hard"] if k == "walk" and d == "right"
    ] == pytest.approx([0.115])
    for j in range(1, 5):
        a.reset(j)
        step(a, o)
    a.reset(6)
    a.choose(o, 300)
    assert not any(k == "walk" and d == "right" for k, d, _, _ in a.menu["hard"])


def test_competes_and_keeps_probe():
    a = agent()
    o = view()
    step(a, o)
    a.reset(1)
    assert a.choose(o, 300)["kind"] == "probe"
    assert a.choose(o, 0)["kind"] == "wait"


def test_learned_risk_survives_transfer():
    k = dict(
        rows=[["move", "mystery", "reach", 1, 0]],
        walk={},
        materials=["mystery"],
        beyond={},
    )
    a = Recheck(12, "K", {"K": k}, {"mystery": dict(attempts=1, deaths=1, loss=1.0)})
    a.reset(0)
    assert a.choose(view(), 120)["actions"][0] != "move_right"
    with pytest.raises(ValueError):
        Recheck(12, "K", {"K": k}, {})
    with pytest.raises(ValueError):
        Recheck(12, "cold", {}, {"mystery": dict(attempts=1, deaths=1, loss=1.0)})


def test_harm_and_safe_rediscovery():
    o = view()
    a = agent()
    a.update(
        o,
        dict(kind="walk"),
        [
            dict(
                request="move_right",
                after=dict(o, pos=[1, 0], inventory=dict(o["inventory"], health=6)),
            )
        ],
    )
    assert a.exposures["mystery"].risk == pytest.approx(1 / 3)
    assert a.walk["mystery"]
    a.choose(o, 300)
    assert all(s < 0 for k, d, _, s in a.menu["hard"] if k == "walk" and d == "right")


@pytest.mark.parametrize("v", [-1, 2, float("nan")])
def test_bad_data(v):
    with pytest.raises(ValueError):
        Exposure(1, 0, v)


def test_one_sample_can_prompt_verification_but_is_not_quota():
    for allow in [True, False]:
        a = Recheck(13, "cold", {}, {}, allow)
        a.reset(0)
        o = view()
        step(a, o)
        g = view("grass")
        a.update(
            g,
            dict(kind="walk"),
            [dict(request="move_right", after=dict(g, pos=[1, 0]))],
        )
        for t in range(12):
            a.evidence.add(
                t, "do", "mystery", (t + 100, 0, 1), {"test": False}, "probe"
            )
        a.reset(21)
        dec = a.choose(o, 8)
        assert (dec.get("purpose") == "verify") == allow
        if allow:
            assert dec["score"] == pytest.approx(0.115)
            assert dec["actions"] == ["move_right"]
            a.update(o, dec, [dict(request="move_right", after=o)])
            assert a.evidence.count["move", "mystery", "reach"] == 2
            a.reset(22)
            assert a.choose(o, 8).get("purpose") != "verify"


def test_full_and_risk_are_identical_before_blocked_evidence():
    a = agent()
    b = Recheck(34, "cold", {}, {}, False)
    b.reset(0)
    assert a.choose(view(), 100) == b.choose(view(), 100)
    assert a.menu == b.menu


def test_rejects_wrong_transplant():
    with pytest.raises(ValueError):
        Recheck(34, "S", {}, {})
