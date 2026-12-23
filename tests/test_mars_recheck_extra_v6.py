import pytest


def test_resource_coverage_and_consumption_differ():
    from experiments.mars_recheck_stock_v6 import coverage, decide

    r = {"start": [1, 1], "prefix": 0, "stocks": [[0, 1]], "success": True}
    assert coverage([r], [[1, 0]]) == (False, True)
    r["stocks"] = [[0, 0]]
    assert coverage([r], [[1, 0]]) == (False, False)
    assert decide("target", False, False, False, []) == (False, 0)
    assert decide("consume", True, False, False, []) == (False, 0)


def test_facility_inference():
    from experiments.mars_recheck_infer_v6 import refine, allowed

    for req in range(4):
        models = set(range(4))
        for pos in (1, 2):
            models = refine(models, pos, allowed(req, pos))
        assert models == {req}
    with pytest.raises(ValueError):
        refine({1}, 0, True)
    with pytest.raises(ValueError):
        refine({1}, 0, None)


def test_online_cannot_see_counterfactual():
    from experiments.mars_recheck_online_v6 import replay

    raw = dict(probes=[[{}] * 4 + [{"craft": True}] for _ in range(2)], rows=[])
    for j in range(128):
        raw["rows"].append(
            dict(
                task=j % 2,
                mask=1,
                records={
                    "rescue": dict(
                        actions=["do", "move_up"], craft=True, location=1, success=True
                    )
                },
            )
        )
    assert replay(raw, "online")["totals"]["steps"] == 258


def test_refuse_missing_qualification():
    from experiments.mars_recheck_policy_v6 import Selector

    learner = Selector("select", 23)
    with pytest.raises(ValueError):
        learner.practice(True, [4] * 31)
