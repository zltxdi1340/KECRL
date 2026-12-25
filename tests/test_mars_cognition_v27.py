import pytest
from collections import Counter
from experiments.mars_cognition_v27 import (
    KEYS,
    BUDGET,
    direction,
    change,
    errors,
    prior_state,
    measure,
    replay,
    decision_log,
    build_panel,
)


def test_exact_boundaries_and_minimum():
    assert direction(3, 0) == 0 and direction(3, 3) == 1
    assert direction(2, 2, 75) is None and direction(10, 5) is None
    assert direction(3, 3, 90) is None and direction(8, 8, 90) == 1
    with pytest.raises(ValueError):
        direction(2, 3)


def test_gains_losses_and_external_disagreement():
    start = dict(a=(0, 0), b=(5, 3), c=(3, 0), d=(3, 3), e=(5, 5), f=(4, 4))
    end = dict(a=(3, 3), b=(20, 18), c=(30, 27), d=(7, 3), e=(6, 6), f=(4, 4))
    panel = {k: [1] * 4 for k in start}
    panel["f"] = [1, 1, 1, 0]
    z = change(start, end, panel, 80)
    assert (
        z["gained"] == 3 and z["lost"] == 1 and z["kept"] == 1 and z["end_mixed"] == 1
    )
    assert z["gain_zero"] == z["gain_weak"] == z["gain_wrong"] == 1


def test_cost_precedes_observation_and_counts_cancellations():
    k = KEYS[1]
    probes = {1: (k, 2), 3: (k, 1), 4: (None, 1)}
    shots, c = replay({k: (2, 2)}, probes, {2: (k, 1, "probe")}, 4, (0, 1, 2, 3, 4))
    assert shots[1][k] == (2, 2) and shots[2][k] == (3, 3)
    assert c["probe_weak"] == 2 and c["probe_strong"] == c["probe_other"] == 1
    assert c["sample_weak"] == 1 and c["sample_strong"] == 0


def test_no_probe_and_empty_subset_are_missing():
    panel = {k: [0] * 4 for k in KEYS}
    log = ({}, {}, Counter(walk=BUDGET))
    empty = measure(prior_state([]), log, panel, 0.25)
    assert empty["probe_share"] is None and empty["strong_auc"] is None
    source = {k: (3, 0) for k in KEYS}
    full = measure(source, log, panel, 0.04)
    assert (
        full["weak_auc"] is None
        and full["c80_end_pass"] == 20
        and full["c80_gained"] == 0
    )
    assert errors({0: source}, panel, [])["end"] is None


def test_reject_reused_paid_step_and_bad_panel():
    e = [1, *KEYS[0], 0, "walk", [0, 0, 1]]
    d = dict(
        j=0,
        offset=0,
        steps=1,
        records=[dict(d=dict(kind="walk"), events=[{}])],
        evidence=[e, e],
    )
    with pytest.raises(AssertionError):
        decision_log([d])
    with pytest.raises(AssertionError):
        build_panel([])


def test_prefix_masking_and_held_out_separation():
    k = KEYS[1]
    probes = {1: (k, 1), 2: (k, 1)}
    log = (
        probes,
        {1: (k, 1, "probe"), 2: (k, 1, "probe")},
        Counter(walk=BUDGET - 2, probe=2),
    )
    pred = prior_state([])
    scores = []
    for label in (0, 1):
        panel = {z: [label] * 4 for z in KEYS}
        shots, _ = replay(pred, *log[:2])
        scores.append(measure(pred, log, panel, errors(shots, panel, KEYS)["auc"]))
    assert scores[0]["auc"] != scores[1]["auc"]
    assert scores[0]["probe_thin"] == scores[1]["probe_thin"] == 2
    assert pred[k] == (0, 0)


def test_density_partition():
    from experiments.report_mars_cognition_v27 import by_density

    parts = by_density(dict(a=(0, 0), b=(2, 0), c=(5, 3), d=(5, 5)))
    assert list(parts.values()) == [["a"], ["b"], ["c"], ["d"]]
