"""Post-audit check on synthetic records only."""
import json

import pytest

pytest.importorskip("scipy")
from experiments import icml_bridge_check_v5 as review


def test_paired_interval_and_zero_variance():
    values = [0.0, 1.0]*24
    result = review.paired(values)
    assert result["lower975"] == pytest.approx(.5-2.0117405137297655*.5/(47**.5))
    with pytest.raises(ValueError):
        review.paired(values[:-1])
    assert review.paired([1/24]*48) == dict(mean=pytest.approx(1/24), ci95=None, lower975=None)
    with pytest.raises(ValueError):
        review.verify_interval(result, dict(result, mean=0))


def test_torn_journal_rejected():
    lines = [json.dumps(dict(event=e, kind="trial", scene="S")) for e in ("begin", "finish")]
    assert review.operations("\n".join(lines)) == {"trial":1}
    with pytest.raises(ValueError):
        review.operations(lines[0])
    with pytest.raises(ValueError):
        review.operations("\n".join(reversed(lines)))


def test_recount_preserves_failed_reuse_and_fallback():
    def cases(n, steps=1):
        return [dict(trace=[0]*steps, success=False, requests=[])]*n
    stages = {f"development_support/{i}":cases(12) for i in range(6)}
    stages.update(before=cases(8), after=cases(8), reuse=cases(48, 2), fallback=cases(48, 3))
    train = dict(stages=stages, seconds=1.0, pid=1, fits={"wood_refill":dict(updates=48, adam_lr=.018)},
                 qualifications={k:dict(pid=2) for k in ("reuse", "fallback")},
                 summary=dict(checks=dict(reuse="failed", fallback="passed")))
    score = dict(trials=cases(24, 4), seconds=1.0)
    row, trials = review.recount(train, score, 1378, 184, 24)
    assert row["steps"] == 1378+72+16+96+144+96
    assert row["wins"] == row["extended"] == 0 and row["fallback"] == row["reuse_attempt"] == 1
    assert row["updates"] == trials["fallback"] == 48
    train["qualifications"]["reuse"]["pid"] = 1
    with pytest.raises(ValueError):
        review.recount(train, score, 1378, 184, 24)
