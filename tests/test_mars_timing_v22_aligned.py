from copy import deepcopy
import pytest
from experiments.audit_mars_timing_v22_aligned import aligned_fork, H
from src.algorithms.mars_growth_v21 import ANY, Memory
from src.algorithms.mars_timing_v22 import Timing


def test_rejected_proposal_keeps_rng_in_aligned_control():
    m = Memory()
    m.fx.discover(ANY, 1, 1, 0)
    d = dict(mode="check", token=ANY, k=1, a=1, span=1, spi="change/0")
    m.fx.execute(1, d, True)
    m.fx.execute(2, d, True)
    o = dict(
        values=(7, 4),
        pos=(0, 0),
        adjacent=(1, 2, 3, 4),
        facing=0,
        here=0,
        terminal=False,
        busy=False,
    )
    m.read(o)
    m.read(dict(o, values=(0, 4), terminal=True))
    assert m.terminal_index == 0
    m.drops[1] = 1
    m.tried.update([0, 1])
    agents = [
        Timing(deepcopy(m), 3, 2, [0, 1], a, [], 1, 420)
        for a in ("spaced", "pooled", "off")
    ]
    for agent in agents:
        agent.start(dict(o, values=(7, 6)))
        agent.choose(o)
        assert not agent.gates
    spaced, aligned, off = agents
    assert spaced.rng.getstate() == aligned.rng.getstate()
    assert aligned.rng.getstate() != off.rng.getstate()


def test_identical_states_with_different_primitive_fail():
    g = dict(t=0, k=1, h=0, scale=8, x=[1.0], spi="a", now=False)
    names = ["context", "pooled", "spaced", "aligned"]
    traces = {
        a: dict(
            gates=[dict(g, now=a == "spaced")],
            records=[dict(d=dict(a=1), events=[0] * H)],
        )
        for a in names
    }
    streams = {
        a: [dict(values=[8, 2], terminal=False, busy=False)] * (H + 1) for a in names
    }
    assert aligned_fork(traces, streams)["aligned"]["now"] is False
    traces["context"]["records"][0]["d"]["a"] = 2
    with pytest.raises(AssertionError):
        aligned_fork(traces, streams)
