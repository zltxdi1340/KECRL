import pytest


def test_four_updates_and_actual_qualification_rates():
    from experiments.mars_sharing_reference_v12 import rates

    q = rates()
    assert q[1] == pytest.approx((1, 0.75))
    assert q[2] == pytest.approx((0.5625, 0.5))
    assert q[3] == pytest.approx((0.1875, 1 / 3))
