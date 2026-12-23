"""Score mutually exclusive one-probe plans within a common decision window."""

from dataclasses import dataclass
from math import isfinite

from experiments.mars_growth_choice_v7 import Option
from experiments.mars_gain_v8 import predict_option
from src.algorithms.epistemic_gain import Belief, Estimate


@dataclass(frozen=True)
class ScoredPlan:
    plan: Option
    information: Estimate
    utility: float


@dataclass(frozen=True)
class Decision:
    chosen: ScoredPlan | None
    no_practice: ScoredPlan | None
    gain_vs_no_practice: float
    plans: tuple[ScoredPlan, ...]


def decide(
    belief: Belief, proposals, remaining, *, info_weight, skill_weight, step_price
):
    """Input (Option, predicted valid-pair probability) for each feasible method.
    Extra bits compare to best evidence-only use of current skills. Utility
    improvement separately compares to the best *net* value without practice.
    """
    if type(remaining) is not int or remaining < 0:
        raise ValueError("invalid budget")
    if any(
        type(w) not in (int, float) or not isfinite(w) or w < 0
        for w in (info_weight, skill_weight, step_price)
    ):
        raise ValueError("invalid weight")
    feasible = []
    for plan, p in proposals:
        if not isinstance(plan, Option):
            raise ValueError("missing plan")
        if plan.step_cap <= remaining:
            feasible.append(predict_option(belief, plan, p, baseline_bits=0.0))
    best_bits = max(
        (z.expected_bits for o, z in feasible if not o.practice_steps), default=0.0
    )
    scored = []
    for o, z in feasible:
        _, estimate = predict_option(belief, o, z.valid, baseline_bits=best_bits)
        value = (
            info_weight * estimate.expected_bits
            + skill_weight * o.competence_delta
            - step_price * o.expected_cost
        )
        scored.append(ScoredPlan(o, estimate, value))

    def best(rows):
        return min(
            (r for r in rows if r.utility > 0),
            key=lambda r: (
                -r.utility,
                r.plan.expected_cost,
                r.plan.practice_steps,
                r.plan.spi,
                r.plan.location,
            ),
            default=None,
        )

    winner = best(scored)
    reuse = best(r for r in scored if not r.plan.practice_steps)
    margin = (winner.utility if winner else 0.0) - (reuse.utility if reuse else 0.0)
    return Decision(winner, reuse, margin, tuple(scored))
