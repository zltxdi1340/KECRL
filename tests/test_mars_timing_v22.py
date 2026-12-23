from copy import deepcopy
import pytest
from experiments.mars_timing_v22 import seeds, ROOTS, LIVES
from src.algorithms.mars_timing_v22 import Timing, HORIZON, estimates, outcome
from src.algorithms.mars_growth_v21 import Memory, ANY


def obs(v=7, terminal=False):
    return dict(
        values=(v, 4),
        pos=(0, 0),
        adjacent=(1, 2, 3, 4),
        facing=0,
        here=0,
        terminal=terminal,
        busy=False,
    )


def test_terminal_and_budget():
    gate = dict(h=0, k=1, scale=7)
    with pytest.raises(AssertionError):
        outcome(obs(), [obs()], gate)
    y = outcome(obs(), [dict(obs(), busy=True), obs(0, True)], gate)
    assert y["alive"] == 1 and y["forced"] == 1 and y["utility"] == 1 / HORIZON - 1
    assert outcome(obs(), [obs()] * HORIZON, gate)["utility"] == 1


def test_context_and_no_leak():
    data = [
        dict(spi="one", h=0, now=now, x=[x], result={"utility": float(now == x)})
        for now in range(2)
        for x in range(2)
        for _ in range(5)
    ]
    for x in (0, 1):
        y = estimates(data, "one", 0, [x], True)
        assert y[x] > y[1 - x]
        assert estimates(data, "one", 0, [x], False) == [0.5, 0.5]
    assert estimates(data, "other", 0, [1], True) == [None, None]
    assert estimates(data, "one", 1, [1], True) == [None, None]
    assert estimates(data[:2], "one", 0, [1], True) == [None, None]


def test_defer_and_restore_selection():
    m = Memory()
    m.fx.discover(ANY, 1, 1, 0)
    d = dict(mode="check", token=ANY, k=1, a=1, span=1, spi="change/0")
    m.fx.execute(1, d, True)
    m.fx.execute(2, d, True)
    m.read(obs())
    m.read(obs(0, True))
    m.drops[1] = 1
    m.tried.update([0, 1])

    def make(arm):
        a = Timing(deepcopy(m), 3, 1, [0, 1], arm, [], 0, 420)
        a.start(dict(obs(), values=(7, 6)))
        return a

    a, b, c = map(make, ("context", "off", "spaced"))
    begin = a.m.digest()
    assert c.choose(obs())["mode"] == "reuse"
    assert a.choose(obs()) == b.choose(obs())
    assert len(a.gates) == 1 and not a.gates[0]["now"]
    assert a.visits == b.visits and a.rng.getstate() == b.rng.getstate()
    assert a.m.digest() == begin
    a.elapsed = 1
    assert a.choose(obs()) == b.choose(obs()) and len(a.gates) == 1
    late = make("spaced")
    late.elapsed = 420 - HORIZON + 1
    late.choose(obs())
    assert not late.gates


def test_identity():
    assert (
        len({seeds(i, j)[0] for i in range(ROOTS) for j in range(LIVES)})
        == ROOTS * LIVES
    )
    with pytest.raises(ValueError):
        seeds(0, LIVES)
