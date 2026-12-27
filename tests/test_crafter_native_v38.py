import pytest
from experiments import crafter_native_v38 as c
from experiments.icml_v30_dev import seed_world


def test_native_setup_and_seed_ranges():
    assert c.seeds("open", 11, 3359, post=True)[0] < 2145900000
    assert c.index("preflight", 0) > c.p.index("open", 47)
    assert 2144000000 + 10000 * c.index("open", 11) + 63 < 2**31
    seed_world(2145500100)
    life = c.native.native_life(False, None, 2145500100, 1)
    assert not life.env._reward
    assert "paddle_a" not in life.env.action_names
    assert not life.act("noop")["dead"]
    assert life.done and life.info["action"] == "noop"


def test_no_inheritance():
    original = c.m.tech.SCOPE
    with c.scope(0):
        a = c.Fork(1, "persistent")
        assert a.skills.scope["name"] == "native38-crafter"
        assert not a.native.qualified and set(a.skills.orders) == {"contact"}
    assert c.m.tech.SCOPE is original
    with pytest.raises(AssertionError):
        c.index("open", 12)
