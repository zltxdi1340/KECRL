from copy import deepcopy

import pytest

from experiments.analyze_alfworld_v4_final import (
    COUNTERS, DIAGNOSTICS, METHODS, NOISE, SCOPES, VIEWS,
    audit_executions, latex, paired_success, read_ep, statistics, table_data,
)


def terminal_step(actual=True, *, truncated=False):
    return {
        "event": "step", "episode": 0, "reward": 0, "terminated": False, "truncated": truncated,
        "v4_execution": {
            "contract": "move/In/fixed_surface/object,receptacle:", "action": "move bowl 1 to sidetable 1",
            "pre_verified": True, "hold": [["At", ["sidetable 1"], True]],
            "expected_hold": [True], "actual_hold": [actual], "target": False,
            "reward": 0, "terminated": False,
        },
    }


def test_reuse_and_post_action_hold_are_required():
    step = terminal_step()
    label = step["v4_execution"]["contract"]
    counts = audit_executions([step], {label: "qualified"})
    assert counts["checked_actions"] == counts["p_hold_literals_checked"] == 1
    assert counts["hold_unverified"] == 0
    assert audit_executions([terminal_step(None, truncated=True)], {label: "qualified"})["hold_unverified"] == 1
    with pytest.raises(ValueError, match="after native stop"):
        audit_executions([terminal_step(False), step], {label: "qualified"})
    with pytest.raises(ValueError, match="active qualified Module"):
        audit_executions([step], {})
    wrong = deepcopy(step)
    wrong["v4_execution"]["action"] = "look"
    with pytest.raises(ValueError, match="primitive action differs"):
        audit_executions([wrong], {label: "qualified"})


def test_contiguous_episode_accepts_zero_actions_but_requires_score():
    reset = {"event": "reset", "role": "final_test", "kind": "reuse"}
    score = {"event": "score", "episode": 0}
    assert read_ep([reset, score]) == [(0, [reset], score)]
    with pytest.raises(ValueError, match="missing episode result"):
        read_ep([reset])
    with pytest.raises(ValueError, match="noncontiguous"):
        read_ep([reset, score, terminal_step()])


def test_exact_sign_flip_and_enumerated_percentile_in_pp():
    right = [{"final_success_count": 20}] * 5
    left = [{"final_success_count": 26}] * 5
    effect = paired_success(left, right)
    assert effect["per_seed"] == [10] * 5 and effect["ci95"] == [10, 10]
    assert effect["p_exact"] == 2 / 32
    left[0] = {"final_success_count": 20}
    assert paired_success(left, right)["p_exact"] == 4 / 32
    assert paired_success(right, right)["p_exact"] == 1


def test_full_matrix_statistics_pair_by_seed_and_reuse_zero_fp_anchor():
    seeds = list(range(5))
    cells = {}
    for seed in seeds:
        modes = [(m, order, 0, "trivalent") for m in METHODS for order in ("default", "reverse")]
        modes += [("Full", "default", rate, view) for rate in NOISE for view in VIEWS
                  if (rate, view) != (0, "trivalent")]
        for method, order, fp, view in modes:
            successes = 20 + seed + int(method == "Full") - int(order == "reverse") - int(view == "closed_world")
            counts = dict.fromkeys(COUNTERS, 1)
            cells[f"{method}:{seed}:{order}:{fp:g}:{view}"] = {
                "final_success_count": successes, "final_success": successes / 60, "online_success": successes / 60,
                "forgetting": 0, "registered_modules": 2, "qualification_candidates": 2, "qualification_rate": 1,
                "final_reuse_coverage": 1, "paired_success_lost": 0,
                "charged": counts, "direct_physical": counts,
                "knowledge": {k: {"v2_bank": False} for k in SCOPES}, "active_rule_scopes": [],
                "diagnostics": {"final": dict.fromkeys(DIAGNOSTICS, 0)},
            }
    stats, plot = statistics({"seeds": seeds, "cells": cells})
    assert len(cells) == 115 and len(plot) == 20
    assert len(stats["paired"]) == 7
    assert stats["paired"]["Static"]["p_holm"] == 7 * 2 / 32
    assert stats["reverse_order"]["Full"]["reverse_minus_default"]["mean"] == pytest.approx(-1 / 60)
    assert stats["fp_robustness"]["0"]["trivalent_minus_closed_world"]["mean"] == pytest.approx(1 / 60)
    assert plot[0]["trivalent_success_count"] == 21
    assert r"\(\pm\)" in latex(list(table_data(stats)))
