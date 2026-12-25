import math
import pytest
from experiments.audit_mars_baselines_v24 import Shadow, predictive_mi
from src.algorithms.mars_ab_v23 import Evidence


@pytest.mark.parametrize("n,h", [(0, 0), (6, 0), (6, 3), (6, 6), (100, 38)])
def test_predictive_joint(n, h):
    a, b = 1 + h, 1 + n - h
    t = a + b
    # Independent calculation by summing the 2x2 joint distribution.
    expected = 0
    for x in (0, 1):
        for y in (0, 1):
            m = (a, b)[x]
            k = (a, b)[y]
            joint = m * (k + int(x == y)) / (t * (t + 1))
            expected += joint * math.log(joint * t * t / (m * k))
    assert predictive_mi(n, h) == pytest.approx(expected, abs=1e-14)


def test_channels():
    for mode in ("count", "predictive", "probe"):
        a = Shadow(mode)
        assert a.uncertainty("move", "z") == (1, 1, 1)
        a.count["move", "z", "reach"] = 6
        u, b, g = a.uncertainty("move", "z")
        orig = Evidence.uncertainty(a, "move", "z")
        assert u == orig[0]
        if mode == "probe":
            assert b == orig[1] and g == u
        else:
            assert g == orig[2]
        a.hits["move", "z", "reach"] = 3
        if mode == "count":
            assert b == a.uncertainty("move", "z")[1] == 9 / 81
        else:
            assert b != a.uncertainty("move", "z")[1]
    with pytest.raises(ValueError):
        predictive_mi(1, 2)
