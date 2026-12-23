"""Guard the independent auditor and deterministic replay."""

import pytest
from experiments.mars_adaptive_audit_v9 import receipt, prior, get_scores
from src.environments.mars_interventions_v9 import SCOPE, SCHEMA


def test_incomplete_state_or_false_outcome_cannot_score():
    active = dict.fromkeys(SCHEMA, True)
    row = dict(
        environment_scope={"scope": SCOPE},
        evidence_validity="valid",
        before_state=active,
        after_state={"make_example": True},
        public_observation={
            "executed": True,
            "inventory_before": dict(
                example=0, **{k[4:]: 1 for k in active if k.startswith("has.")}
            ),
            "inventory_after": {"example": 0},
        },
        intervention_metadata=dict(
            target="make_example", window=1, base_id="9/make_example", removed=None
        ),
    )
    with pytest.raises(AssertionError):
        receipt(row, "make_example", 9, active)
    row["public_observation"]["inventory_after"]["example"] = 1
    assert receipt(row, "make_example", 9, active)[1]
    with pytest.raises(AssertionError):
        receipt(row, "make_example", 10, active)
    with pytest.raises(AssertionError):
        receipt(row, "make_example", 9, {**active, "has.coal": False})


def test_hypotheses_are_conditioned_on_success_not_recipe():
    features = frozenset(SCHEMA[:2])
    hyps = prior([(features, True)])
    assert len(hyps) == 4
    assert set(get_scores(hyps)) == features
    assert prior(
        [(features, True), (frozenset(), False), (frozenset([SCHEMA[0]]), True)]
    ) == [frozenset([SCHEMA[0]])]
