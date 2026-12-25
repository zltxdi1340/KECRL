import pytest
from experiments.icml_v29_factorial import ARMS, agent, effects, seeds, bindings, N


def test_orthogonal_switches():
    assert len(ARMS) == 4 and bindings()
    for m in ARMS:
        a = agent("online", 0, m)
        assert a.allow_verify and (a.develop, a.use) == (
            bool(int(m[0])),
            bool(int(m[1])),
        )
    with pytest.raises(AssertionError):
        agent("online", 0, "12")


def test_independent_streams():
    worlds = {
        seeds(stage, i, j)[0]
        for stage in ("pilot", "online", "panel")
        for i in range(N)
        for j in (0, 319, 4199)
    }
    assert len(worlds) == 9 * N and min(worlds) > 2115000000
    with pytest.raises(AssertionError):
        seeds("online", N, 0)


def test_effects():
    r = effects(dict(zip(ARMS, [10, 9, 6, 3])))
    assert (
        r["practice"] == 2
        and r["use"] == 5
        and r["joint"] == 7
        and r["interaction"] == 2
    )
