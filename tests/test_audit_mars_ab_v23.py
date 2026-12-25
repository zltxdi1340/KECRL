import pytest


def test_old_items_and_exact_null():
    from experiments.audit_mars_ab_v23 import cl, contrast

    s = cl([{"x": x} for x in (0.25, 0.2, 0.1, 0.15, 0.17)], ["x"])
    assert s["forget"] == pytest.approx(0.07)
    assert s["backward"] == pytest.approx(0.03)
    assert s["auc"] == pytest.approx((0.25 + 0.4 + 0.2 + 0.30 + 0.17) / 8)
    assert contrast([0.1] * 4)["p"] == 1 / 16
    assert contrast([0] * 4)["p"] == 1


def test_unseen_and_ineligible():
    from experiments.audit_mars_ab_v23 import b_score

    result = b_score([], [dict(kind="do", tile="tree", field="wood", y=1)], 100)
    assert result["auc"] == 0.25 and result["backward"] is None
    assert result["covered"] == 0


def test_exclusive_progress(tmp_path):
    from experiments.audit_mars_ab_v23 import publish

    path = tmp_path / "progress.json"
    publish(path, dict(x=1))
    publish(path, dict(x=1))
    with pytest.raises(AssertionError):
        publish(path, dict(x=2))
