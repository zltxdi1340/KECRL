"""Budgeted success over an independent finite distribution of transition requests."""

from dataclasses import dataclass
from math import fsum, isfinite
from typing import Mapping


def probability(x):
    if type(x) not in (float, int) or not isfinite(x) or not 0 <= x <= 1:
        raise ValueError("expected probability in [0,1]")
    return x


@dataclass(frozen=True)
class TransitionPanel:
    """Each request admits one of several plans. Plans must fit the same step budget.

    Supply the estimated success probability of each feasible plan. Missing plans
    are unavailable. Choose once, before seeing the outcome. No free retries.
    """

    alternatives: tuple[tuple[str, ...], ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        if not self.alternatives or len(self.weights) != len(self.alternatives):
            raise ValueError("empty or mismatched distribution")
        if (
            any(not probability(w) for w in self.weights)
            or abs(fsum(self.weights) - 1) > 1e-12
        ):
            raise ValueError("need positive normalized task weights")
        if any(
            not g
            or any(type(t) is not str or not t for t in g)
            or len(set(g)) != len(g)
            for g in self.alternatives
        ):
            raise ValueError("invalid plan alternatives")

    def score(self, plans: Mapping[str, float]):
        for v in plans.values():
            probability(v)
        return fsum(
            w * max(plans.get(t, 0.0) for t in g)
            for w, g in zip(self.weights, self.alternatives, strict=True)
        )

    def gain(
        self,
        plans: Mapping[str, float],
        candidate: str,
        qualified_success: float,
        gate: float,
    ):
        """Frozen-library addition. Failed qualification leaves the library unchanged."""
        if not any(candidate in g for g in self.alternatives):
            raise ValueError("candidate outside declared panel")
        before = self.score(plans)
        after = {
            **plans,
            candidate: max(plans.get(candidate, 0.0), probability(qualified_success)),
        }
        return probability(gate) * (self.score(after) - before)
