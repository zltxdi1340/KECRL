from copy import deepcopy
from experiments import mars_feedback_v34 as f
from experiments.check_mars_feedback_v34 import Outcomes, censor
from src.skills.mars_cold_v32 import profile


def obs(**stock):
    return dict(
        pos=[0, 0],
        near=dict(up="stone", left="grass", down="path", right="table"),
        here="grass",
        facing="up",
        objects={},
        dead=False,
        sleeping=False,
        inventory={
            **dict.fromkeys((*f.v.RESOURCES, *f.v.TOOLS), 0),
            "sapling": 0,
            "health": 9,
            "food": 9,
            "drink": 9,
            "energy": 9,
            **stock,
        },
    )


def test_history_scope():
    a = f.Fork(1, "persistent")
    a.reset(0)
    o = obs()
    act = "make_wood_pickaxe"
    a.native.observe(1, dict(kind="tech_try", actions=[act]), o, act, deepcopy(o))
    rows = {}
    for arm in f.ARMS:
        b = f.fork(a, arm)
        b.reset(0)
        assert b.j == 1
        b.choose(o, 420)
        rows[arm] = next(
            r for r in b.menu["technology"] if r[0] == "manufacture/wood_pickaxe"
        )
        assert b.native.history.n[profile(o, act)] == int(arm != "reset")
    assert rows["full"] == rows["no_reuse"]
    assert rows["no_context"][1:4] == [0, 1, 0] and rows["full"][1:4] == [1, 1, 0]
    assert rows["reset"][1:4] == [0, 0, 0]


def test_no_reuse_keeps_primitive_and_qualification():
    a = f.Fork(1, "persistent")
    o = obs(wood=1)
    y = obs(wood_pickaxe=1)
    key = "manufacture/wood_pickaxe"
    act = "make_wood_pickaxe"
    a.reset(0)
    a.native.observe(1, dict(kind="tech_try", actions=[act]), o, act, y)
    for j in [1, 2]:
        a.reset(j)
        rule = a.native.pending[key].rules[key]
        a.native.observe(
            1 + j,
            dict(kind="tech_check", tech=key, actions=[act], ref=rule.ref),
            o,
            act,
            y,
        )
    for arm in f.ARMS:
        b = f.fork(a, arm)
        b.reset(0)
        b.choose(o, 420)
        assert key in b.native.qualified
        assert (key in [x[0] for x in b.menu["technology"]]) == (arm == "no_reuse")


def test_endpoint():
    o = Outcomes()
    a = obs(wood_pickaxe=1)
    b = obs(wood_pickaxe=1, stone=1)
    o.add(0, set(), a, "do", b, "probe")
    o.add(0, set(), obs(), "do", obs(), "probe")
    for _ in range(3):
        o.add(1, set(), a, "do", b, "tech_use")
    o.add(2, {(0, -1)}, a, "do", b, "probe")
    o.add(2, set(), a, "do", dict(b, dead=True), "probe")
    assert not o.repeated()
    o.add(3, set(), a, "do", b, "probe")
    assert o.repeated() == {"stone"}


def test_unfinished_kept():
    assert censor({"a", "b"}, {"a": 100, "c": 12}, 300) == 200
    assert censor(set(), {}, 300) == 300


def test_seed_identity():
    seeds = [
        f.seeds(stage, i, j, post=post)[0]
        for stage, (n, w, b) in f.STAGES.items()
        for i in range(n)
        for post in [False, True]
        for j in [0, (b if post else w) - 1]
    ]
    assert len(set(seeds)) == len(seeds) and max(seeds) < 2**31
