"""One-decision prototype. Forecasts are inputs, not learned by this module."""

from dataclasses import dataclass
from math import isfinite, log2
from experiments.mars_recheck_infer_v6 import allowed


def information_bits(hypotheses, location):
    """Equal priors, deterministic intervention; no credit for outcome noise."""
    if type(location) is not int or location not in range(4) or not hypotheses:
        raise ValueError("invalid evidence state")
    if any(type(h) is not int or h not in range(4) for h in hypotheses):
        raise ValueError("invalid prerequisite")
    if len(hypotheses) != len(set(hypotheses)):
        raise ValueError("duplicate hypothesis")
    p = sum(allowed(h, location) for h in hypotheses) / len(hypotheses)
    return -sum(q * log2(q) for q in (p, 1 - p) if q > 0)


@dataclass(frozen=True)
class Option:
    spi: str
    practice_steps: int
    evidence_chance: float
    competence_delta: float
    expected_cost: float
    step_cap: int
    location: int
    qualified: bool = False

    def __post_init__(self):
        if (
            not self.spi
            or type(self.practice_steps) is not int
            or type(self.step_cap) is not int
        ):
            raise ValueError("missing ID or invalid budget")
        if type(self.qualified) is not bool or (
            not self.practice_steps and not self.qualified
        ):
            raise ValueError("reuse requires independent qualification")
        if (
            not 0 <= self.practice_steps <= self.step_cap
            or not 0 < self.expected_cost <= self.step_cap
        ):
            raise ValueError("inconsistent cost bound")
        if not 0 <= self.evidence_chance <= 1 or not -1 <= self.competence_delta <= 1:
            raise ValueError("invalid forecast")
        if self.practice_steps == 0 and self.competence_delta != 0:
            raise ValueError("no training credit for frozen reuse")
        if type(self.location) is not int or self.location not in range(4):
            raise ValueError("invalid location")


def choose(hypotheses, options, remaining, *, info_weight, skill_weight, step_price):
    """Compare full plans for one window. None denotes a reversible pause."""
    if type(remaining) is not int or remaining < 0:
        raise ValueError("invalid remaining budget")
    if any(not isfinite(w) or w < 0 for w in (info_weight, skill_weight, step_price)):
        raise ValueError("invalid weight")
    ranking = []
    for o in options:
        if o.step_cap > remaining:
            continue
        gain = o.evidence_chance * information_bits(hypotheses, o.location)
        value = (
            info_weight * gain
            + skill_weight * o.competence_delta
            - step_price * o.expected_cost
        )
        if value > 0:
            ranking.append((value, o))
    if not ranking:
        return None
    return min(
        ranking,
        key=lambda pair: (
            -pair[0],
            pair[1].expected_cost,
            pair[1].practice_steps,
            pair[1].spi,
            pair[1].location,
        ),
    )[1]
