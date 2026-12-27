import pytest

from experiments import mars_access_v35 as x
from test_mars_feedback_v34 import obs


def test_seed_domains_and_archive_isolation():
    worlds = [
        x.seeds(stage, i, j, post=post)[0]
        for stage, (n, p, b) in x.STAGES.items()
        for i in range(n)
        for post in (False, True)
        for j in range(b if post else p)
    ]
    assert len(worlds) == len(set(worlds))
    assert 2143000000 <= min(worlds) <= max(worlds) < 2**31
    assert x.old.STAGES["open"][0] == 24
    assert x.old.OUT != x.OUT
    with pytest.raises(AssertionError):
        x.seeds("open", 40, 0, post=False)


def test_families_and_retry():
    a = x.Fork(11, "persistent")
    o = obs(wood=1)
    for j in range(3):
        a.reset(j)
        for key, act, end in [
            ("manufacture/wood_pickaxe", "make_wood_pickaxe", obs(wood_pickaxe=1)),
            ("acquire/stone", "do", obs(wood=1, stone=1)),
        ]:
            d = dict(kind="tech_try", actions=[act])
            if j:
                d.update(
                    kind="tech_check",
                    tech=key,
                    ref=a.native.pending[key].rules[key].ref,
                )
            a.native.observe(2 * j + 1 + int(act == "do"), d, o, act, end)
    assert len(a.native.qualified) == 2
    a.reset(3)
    a.choose(o, 420)
    assert a.arm == "kecrl"
    for arm in x.ARMS:
        b = x.fork(a, arm)
        b.reset(0)
        b.choose(o, 420)
        seen = {k.split("/")[0] for k in b.native.qualified}
        assert seen == {"manufacture", "acquire"}
        offers = {k: h for k, _, _, _, h, *_ in b.menu["technology"]}
        assert ("manufacture/wood_pickaxe" in offers) == (arm not in ("prep", "full"))
        if arm in ("no_reuse", "retry"):
            assert (offers["manufacture/wood_pickaxe"] == 0.32) == (arm == "retry")
        assert offers["manufacture/iron_pickaxe"] != 0.32
    assert type(a.native.history) is x.Attempts


def test_factorial_differences():
    r = {
        "scores": {
            k: {"metrics": {"new_minerals": n}} for k, n in zip(x.ARMS, [3, 2, 1, 1, 0])
        }
    }
    d = x.differences([r])
    assert [v["mean"] for v in d.values()] == [2, 2, 1, 1, 0, 1, 3]
