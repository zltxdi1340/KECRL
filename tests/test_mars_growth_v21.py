from copy import deepcopy
import pytest
from src.algorithms.mars_growth_v21 import Memory, Learner, more
from src.skills.mars_growth_v21 import Effects


def obs(values, terminal=False, busy=False):
    return dict(
        values=values,
        pos=(0, 0),
        adjacent=(1, 2, 3, 4),
        here=1,
        facing=0,
        busy=busy,
        terminal=terminal,
    )


def test_induce_terminal_index_and_retract():
    m = Memory()
    m.read(obs([4, 3, 0]))
    assert m.terminal_index is None
    m.read(obs([0, 2, 0], True))
    assert m.terminal_index is None
    m.read(obs([4, 1, 0]))
    assert m.terminal_index == 0
    m.read(obs([0, 1, 0]))
    assert m.terminal_index is None


def test_growth_carries_no_position_history():
    m = Memory()
    a = Learner(m, 0, 13, range(4))
    o = obs([1, 5])
    a.start(o)
    a.choose(o)
    a.learn(o, dict(a=1, mode="sample"), [obs([1, 3])])
    a.learn(obs([1, 3]), dict(a=2, mode="probe"), [obs([1, 5])])
    b = Learner(m, 1, 14, range(4))
    assert not b.visits and not b.local and b.m.tried[1] == 1
    assert len(list(m.fx.eligible(1))) == 1 and not list(m.fx.eligible(0))
    assert m.digest() != Memory().digest()


def test_two_distinct_future_lives():
    fx = Effects()
    fx.discover(1, 2, 3, 0)
    d = dict(token=1, k=2, a=3, span=1, spi="change/0", mode="check")
    with pytest.raises(AssertionError):
        fx.execute(0, d, True)
    assert fx.execute(1, d, True) is None
    with pytest.raises(AssertionError):
        fx.execute(1, d, True)
    assert fx.execute(2, d, True)
    with pytest.raises(AssertionError):
        fx.execute(2, dict(d, mode="reuse"), True)
    assert fx.execute(3, dict(d, mode="reuse"), True) is None


def test_failed_check_and_span_binding():
    fx = Effects()
    fx.discover(3, 1, 2, 0, 3)
    d = dict(token=3, k=1, a=2, span=1, spi="change/0", mode="check")
    with pytest.raises(AssertionError):
        fx.execute(1, d, False)
    fx.execute(1, dict(d, span=3), False)
    assert not fx.live and not fx.library.modules


def test_stop_on_context_or_gain_and_busy():
    x = obs([3])
    assert more(x, dict(span=4), [x])
    assert not more(x, dict(span=4), [obs([4])])
    assert not more(x, dict(span=4), [dict(x, facing=1)])
    assert more(x, {}, [dict(x, busy=True)])
    assert not more(x, dict(span=4), [dict(x, busy=True), x])


def test_memory_digest_and_decision_repeat():
    m = Memory()
    x = obs([5])
    agent = Learner(m, 1, 55, range(19))
    agent.start(x)
    other = deepcopy(agent)
    assert agent.choose(x) == other.choose(x)
    assert m.digest() == other.m.digest()
