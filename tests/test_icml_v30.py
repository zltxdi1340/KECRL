import pytest
from experiments import icml_v30 as exp
from src.algorithms.mars_marginal_v30 import observable_support, exclusive
from src.algorithms.mars_ab_v23 import Evidence, CHANNELS


def test_observable():
    e = Evidence()
    inv = dict.fromkeys(CHANNELS, 0)
    assert observable_support(e, "a", inv) == 1.0
    e.add(1, "do", "a", (0, 1, 0), {k: int(k == "wood") for k in CHANNELS}, "probe")
    assert observable_support(e, "a", inv) == pytest.approx(2 / 3)
    inv["wood"] = 9
    assert observable_support(e, "a", inv) == pytest.approx(1 / 3)
    assert observable_support(e, "a", dict.fromkeys(CHANNELS, 9)) == 0
    assert len(e.count) == len(CHANNELS)


def test_opportunities():
    a = exclusive({(2, 0): "b"}, {"b": True}, {(0, 0)})
    assert len(a) == 3 and (1, 0) not in a
    assert (1, 0) in exclusive({(2, 0): "b"}, {"b": False}, {(0, 0)})


def test_variants():
    actors = {k: exp.agent("pilot", 0, k) for k in exp.ARMS}
    assert len(actors) == 15 and all(a.allow_verify for a in actors.values())
    assert actors["probe_base"].rule == "count_base"
    assert actors["count_random"].rule == "count_joint"
    assert actors["eager"].rule == "eager"
    assert [
        (actors[k].change_probe, actors[k].change_practice) for k in exp.ARMS[:4]
    ] == [(True, True), (True, False), (False, True), (True, False)]
    assert len({str(a.skills.orders) for a in actors.values()}) == 1
    with pytest.raises(AssertionError):
        exp.agent("online", 48, "full")


def test_streams():
    indices = (
        [("panel", 64 + i) for i in range(24)]
        + [("diagnosis", i) for i in range(24)]
        + [("pilot", 0)]
        + [(s, i) for s in ("online", "panel") for i in range(48)]
    )
    assert len(
        {exp.seeds(s, i, j)[0] for s, i in indices for j in (0, 4199)}
    ) == 2 * len(indices)
    with pytest.raises(AssertionError):
        exp.seeds("panel", 100, 0)


def test_contrasts_and_gate():
    r = {m: {"auc": i / 1000} for i, m in enumerate(exp.ARMS)}
    diff = exp.differences(r)
    assert (
        len(diff) == 14
        and diff["practice"] == 0.001
        and diff["probe"] == 0.002
        and diff["library"] == 0.003
    )
    assert diff["count_base"] == 0.006
    with pytest.raises(AssertionError):
        exp.summarize([r])
    with pytest.raises(AssertionError):
        exp.panel_checks([], 0)
