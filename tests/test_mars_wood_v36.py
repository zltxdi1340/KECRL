import pytest
from experiments import mars_wood_v36 as m
from test_mars_feedback_v34 import obs


def test_allowed():
    assert [m.enabled(k, m.WOOD) for k in m.ARMS] == [True, True, False, False, False]
    for other in ["acquire/stone", "place/table", "manufacture/wood_pickaxe"]:
        assert [m.enabled(k, other) for k in m.ARMS] == [
            True,
            False,
            True,
            False,
            False,
        ]
    with pytest.raises(ValueError):
        m.enabled("unknown", m.WOOD)


def test_memory_keeps_other_probes():
    a = m.Fork(0, "persistent")
    a.reset(0)
    a.yields["stone"].add("wood")
    for arm in m.ARMS:
        b = m.fork(a, arm)
        b.reset(0)
        o = obs()
        b.evidence.select(o)
        b.evidence.count["do", "stone", "stone"] = 10
        b.choose(o, 420)
        scores = [
            s for kind, d, _, s in b.menu["hard"] if kind == "probe" and d == "up"
        ]
        assert len(scores) == 1 and (scores[0] == 0.32) == (arm == "memory")
        b.choose(obs(wood=9), 420)
        assert all(
            s < 0.32
            for kind, d, _, s in b.menu["hard"]
            if kind == "probe" and d == "up"
        )
        assert b.yields is not a.yields
    assert a.arm == "kecrl"


def test_independent_streams():
    assert m.seeds("open", 31, 3359, post=True)[0] < 2**31
    assert m.seeds("preflight", 0, 0, post=False)[0] > 2144390063
    with pytest.raises(AssertionError):
        m.seeds("open", 32, 0, post=False)
