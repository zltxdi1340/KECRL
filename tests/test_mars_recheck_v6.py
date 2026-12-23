import pytest
from experiments.mars_recheck_policy_v6 import Selector, Outcome, estimate


def test_budgeted_composition():
    arrivals = [2, 4, 4, None]
    assert estimate(arrivals, [Outcome(True, 7, False)]) == 0.25
    assert estimate(arrivals, [Outcome(True, 3, False)]) == 0.75
    assert estimate(arrivals, [Outcome(True, 7, False)], False) == 0.75
    assert estimate(arrivals, [Outcome(False, 1, False)]) == 0
    with pytest.raises(ValueError):
        estimate([], [])


def prefill(name):
    s = Selector(name, 777)
    for i in range(24):
        c = (i % 3, i % 6 // 3)
        a, attempt = s.choose(c)
        assert a == i // 6 % 2 and not attempt
        hit = bool(a or (c[1] and c[0] != 2))
        s.feedback(Outcome(hit, 3 if c[0] == 0 else 7, not a and not c[1]))
    return s


def test_no_release_keeps_data():
    s = prefill("select")
    old = dict(s.history)
    s.practice(False, [2] * 32)
    assert s.history == old and not s.prior and not s.forced
    with pytest.raises(ValueError):
        s.practice(True, [2] * 32)


def test_selective_event():
    s = prefill("select")
    s.practice(True, [2] * 16 + [4] * 8 + [None] * 8)
    assert set(s.prior) == {((i, 0), 0) for i in range(3)}
    assert s.prior[((1, 0), 0)] == (4, 8)
    assert s.forced == {(0, 0): (0, 4)}
    for i in range(5):
        a, probe = s.choose((0, 0))
        assert probe == (i < 4)
        s.feedback(Outcome(False, 4, True))
    assert a == 1


def test_one_selected_outcome():
    s = Selector("first", 12)
    s.choose((1, 0))
    with pytest.raises(ValueError):
        s.choose((1, 0))
    with pytest.raises(ValueError):
        s.feedback({"success": True, "hidden": True})
    s.feedback(Outcome(False, 2, False))
    with pytest.raises(ValueError):
        s.feedback(Outcome(False, 2, False))


def test_native_design():
    pytest.importorskip("mars")
    from experiments.mars_recheck_v6 import design
    from collections import Counter

    seeds = set()
    ids = design()
    assert len(ids) == 16
    for roles in ids.values():
        for key in ("train", "qual", "check", "flow"):
            for item in roles[key]:
                assert item["seed"] not in seeds
                seeds.add(item["seed"])
        assert set(
            Counter((x["case"], x["given"]) for x in roles["flow"][:72]).values()
        ) == {12}
