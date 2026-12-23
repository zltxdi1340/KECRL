"""One budget window. Each opportunity bundles distinct outcome graphs."""

from dataclasses import dataclass
from math import fsum, isfinite


@dataclass(frozen=True)
class Record:
    before: int
    after: int
    trials: int

    def __post_init__(self):
        if any(
            type(n) is not int for n in (self.before, self.after, self.trials)
        ) or not (
            self.trials > 0
            and 0 <= self.before <= self.trials
            and 0 <= self.after <= self.trials
        ):
            raise ValueError("invalid experience")


@dataclass(frozen=True)
class Offer:
    spi: str
    module: str | None
    questions: tuple[tuple[str, float], ...]
    practice: int
    checks: int
    history: tuple[Record, ...]

    def __post_init__(self):
        if (
            not self.spi
            or not self.questions
            or any(type(x) is not int or x < 0 for x in (self.practice, self.checks))
        ):
            raise ValueError("missing specification or invalid steps")
        if len({k for k, _ in self.questions}) != len(self.questions) or any(
            not k or type(x) not in (int, float) or not 0 < x <= 1 + 1e-12
            for k, x in self.questions
        ):
            raise ValueError(
                "one informative binary question per independent graph required"
            )
        if self.module is not None:
            if not self.module or self.practice or self.checks or self.history:
                raise ValueError("inconsistent frozen reuse")
        elif (
            not self.practice
            or not self.checks
            or not self.history
            or any(
                not isinstance(r, Record) or r.trials != self.checks
                for r in self.history
            )
        ):
            raise ValueError("missing comparable training history")


@dataclass(frozen=True)
class Bid:
    spi: str
    mode: str
    q: float
    delta: float
    expected_bits: float
    expected_steps: float
    cap: int
    value: float


def decide(offers, budget, *, price, skill_weight, pair_steps=3):
    if (
        type(budget) is not int
        or budget < 0
        or type(pair_steps) is not int
        or pair_steps <= 0
        or any(
            type(w) not in (int, float) or not isfinite(w) or w < 0
            for w in (price, skill_weight)
        )
    ):
        raise ValueError("invalid budget or preference")
    bids = {}
    for o in offers:
        if o.spi in bids:
            raise ValueError("duplicate plan")
        if o.module:
            q, delta = 1.0, 0.0
        else:
            q = (1 + sum(r.after == r.trials for r in o.history)) / (2 + len(o.history))
            delta = fsum((r.after - r.before) / r.trials for r in o.history) / len(
                o.history
            )
        pairs = pair_steps * len(o.questions)
        fixed = o.practice + o.checks
        bits = q * fsum(b for _, b in o.questions)
        cost = fixed + q * pairs
        bids[o.spi] = Bid(
            o.spi,
            "reuse" if o.module else "develop",
            q,
            delta,
            bits,
            cost,
            fixed + pairs,
            bits + skill_weight * delta - price * cost,
        )
    winner = min(
        (b for b in bids.values() if b.cap <= budget and b.value > 0),
        key=lambda b: (-b.value, b.expected_steps, b.spi),
        default=None,
    )
    return winner, bids
