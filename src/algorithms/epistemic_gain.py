"""Read-only finite hypothesis forecasts. No writes to Knowledge or Skill registries."""

from dataclasses import dataclass
from math import exp, fsum, isfinite, log2
from typing import Sequence


def _prob(x):
    if type(x) not in (int, float) or not isfinite(x) or not 0 <= x <= 1:
        raise ValueError("expected a finite probability")


def _entropy(p):
    return -fsum(x * log2(x) for x in (p, 1 - p) if x > 0)


@dataclass(frozen=True)
class Belief:
    """Read-only posterior for one question in one fixed scope."""

    scope: str
    question: str
    mass: tuple[float, ...]

    def __post_init__(self):
        if not self.scope or not self.question or not isinstance(self.mass, tuple):
            raise ValueError("missing scope, question or immutable prior")
        for x in self.mass:
            _prob(x)
        if abs(fsum(self.mass) - 1) > 1e-12:
            raise ValueError("hypothesis probabilities must sum to one")


@dataclass(frozen=True)
class Probe:
    scope: str
    question: str
    key: str
    likelihood: tuple[float, ...]

    def __post_init__(self):
        if (
            not self.scope
            or not self.question
            or not self.key
            or not isinstance(self.likelihood, tuple)
        ):
            raise ValueError("missing probe metadata")
        for x in self.likelihood:
            _prob(x)

    def _check(self, belief):
        if (self.scope, self.question, len(self.likelihood)) != (
            belief.scope,
            belief.question,
            len(belief.mass),
        ):
            raise ValueError("probe and posterior mismatch")

    def information(self, belief: Belief):
        """Mutual information of a valid binary observation, in bits."""
        self._check(belief)
        p = fsum(w * x for w, x in zip(belief.mass, self.likelihood))
        noise = fsum(w * _entropy(x) for w, x in zip(belief.mass, self.likelihood))
        return max(0.0, _entropy(min(1.0, p)) - noise)

    def conditional(self, belief: Belief, result: bool):
        """Hypothetical update only. Evidence validation belongs to the adapter."""
        self._check(belief)
        if type(result) is not bool:
            raise ValueError("need a binary response")
        mass = [
            w * (x if result else 1 - x) for w, x in zip(belief.mass, self.likelihood)
        ]
        denom = fsum(mass)
        if not denom:
            raise ValueError("response outside hypothesis support")
        return Belief(belief.scope, belief.question, tuple(x / denom for x in mass))


@dataclass(frozen=True)
class Estimate:
    valid: float
    bits_if_valid: float
    expected_bits: float
    extra_bits: float


def forecast(belief: Belief, probe: Probe, valid: float, *, baseline_bits: float):
    """One attempt; validity independent of the queried hypothesis, given context."""
    _prob(valid)
    if type(baseline_bits) not in (int, float) or not 0 <= baseline_bits <= 1:
        raise ValueError("invalid one-observation comparator")
    bits = probe.information(belief)
    return Estimate(valid, bits, valid * bits, valid * bits - baseline_bits)


def predict_access(
    current: float, other_pairs: Sequence[tuple[float, float]], bandwidth=0.25
):
    """Local mean over historical (current access, later access) pairs."""
    _prob(current)
    if not other_pairs or not isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("need reference curves and positive bandwidth")
    for x, y in other_pairs:
        _prob(x)
        _prob(y)
    distances = [abs(x - current) for x, _ in other_pairs]
    best = min(distances)
    weights = [exp(-(d - best) / bandwidth) for d in distances]
    return fsum(w * y for w, (_, y) in zip(weights, other_pairs)) / fsum(weights)
