from copy import deepcopy
import pytest
from src.knowledge.mars_return_v18 import LocalEvidence, CHANNELS
from experiments.audit_mars_return_v18 import metrics, score, paired, validate_pair
from experiments.mars_return_v18 import Life


def obs():
    return dict(
        pos=[0, 0],
        near=dict(right="water", left="grass", up="edge", down="edge"),
        facing="right",
        inventory={k: 0 for k in CHANNELS},
        dead=False,
    )


def test_saturated_and_repeat():
    e = LocalEvidence()
    o = obs()
    o["inventory"]["drink"] = 9
    e.record(1, o, o)
    assert "water/drink" not in e.predictions()
    with pytest.raises(ValueError):
        e.record(2, o, o)
    o["pos"] = [0, 1]
    o["inventory"]["wood_pickaxe"] = 1
    with pytest.raises(ValueError):
        e.record(3, o, o)


def test_blind_control():
    a, b = Life(1, "multi"), Life(1, "locked")
    o = obs()
    assert a.choose(o, 0) == b.choose(o, 0)
    b.disabled.add("water")
    assert b.choose(o, 0)["kind"] == "probe"
    b.evidence.record(1, o, o)
    assert b.choose(o, 1)["tile"] == "grass"
    assert o["near"]["right"] == "water"


def test_metric_and_death():
    samples = {"tree": [(1, 1), (3, 1), (4, 1)], "stone": [(6, 0), (7, 0), (8, 0)]}
    s = score(samples, 4)
    assert s["supported"] == 2 and s["new"] == 1 and s["first"] == 1
    assert s["after"] == pytest.approx(0.84)
    assert s["area"] == pytest.approx(
        sum(metrics(samples, t)[0] for t in range(1, 241)) / 240
    )
    assert metrics({"grass": [(1, 1)]}, 1)[0] < 0
    assert score({}, None)["area"] == 0


def test_prefix_tamper():
    a = dict(initial={}, gate=3, records=[dict(t=0), dict(t=3)])
    b = deepcopy(a)
    b["records"][1]["different"] = True
    validate_pair(a, b)
    b["records"][0]["different"] = True
    with pytest.raises(AssertionError):
        validate_pair(a, b)
    a["gate"] = b["gate"] = None
    with pytest.raises(AssertionError):
        validate_pair(a, b)


def test_pairing():
    a = [dict(gain=x) for x in (1, 3, 7)]
    b = [dict(gain=x) for x in (0, 2, 6)]
    assert paired(a, b, "gain")["lo"] == 1
    with pytest.raises(ValueError):
        paired(a, b[:-1], "gain")
