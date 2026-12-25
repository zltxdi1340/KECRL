import pytest
from experiments.icml_final_v29 import (
    ARMS,
    COMP,
    ABLATE,
    Recheck,
    controller,
    seeds,
    N,
    LegacyMenu,
)
from experiments.stats_icml_final_v29 import infer, families


def test_conditions_and_identity():
    assert len(set(ARMS)) == len(ARMS) == 21
    assert (
        len(
            {
                seeds(s, i, 0)[0]
                for s in ("pilot", "donor", "target", "panel")
                for i in range(N)
            }
        )
        == N * 4
    )
    assert type(controller(0, "cold", "full", {}, {})) is Recheck
    for rule in COMP + ABLATE:
        p = controller(1, "cold", rule, {}, {})
        assert type(p) is Recheck and p.allow_verify and p.rule == rule
    with pytest.raises(AssertionError):
        controller(2, "cold", "other", {}, {})


def test_ablations():
    b = {"K": dict(rows=[], materials=[], walk={}, beyond={})}
    assert not controller(1, "K", "risk", b, {}).allow_verify
    assert isinstance(controller(1, "K", "legacy", b, {}), LegacyMenu)
    assert controller(1, "cold", "count_joint", {}, {}).use
    assert not controller(1, "cold", "eer", {}, {}).use
    assert not controller(1, "cold", "fixed", {}, {}).develop


def test_one_equal_weight_contrast_per_root():
    r = {
        a
        + "_"
        + m: dict(
            live=0.0,
            development=5,
            common=0.0,
            weak=0.0,
            reuse=0,
            repeat_walk_died=0,
            sparse=None,
            deaths=0,
        )
        for a, m in ARMS
    }
    r["cold_full"]["live"] = 0.1
    r["S_full"]["live"] = 0.2
    assert families(r)["transfer"]["knowledge"] == pytest.approx(0.15)
    result = infer([r] * 4)
    assert result["mechanism"]["recheck"]["n"] == 0
    assert not result["transfer"]["knowledge"]["passed"]
    assert len(result["competitors"]) == 8 and len(result["mechanism"]) == 10
