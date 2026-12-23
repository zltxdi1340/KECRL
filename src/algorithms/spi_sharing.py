"""Exact model averaging over partitions of a small, comparable SPI family."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, lgamma, exp, log

from src.algorithms.skill_investment import Record


@dataclass(frozen=True)
class Forecast:
    q: float
    delta: float


def logsum(xs):
    m = max(xs)
    return m + log(fsum(exp(x - m) for x in xs))


def estimate(histories, *, binary=False):
    """Map opaque SPI ids to record sequences for a single dose and qualification gate."""
    if not 1 <= len(histories) <= 10 or any(
        not isinstance(k, str) or not k or not v for k, v in histories.items()
    ):
        raise ValueError("need 1..10 observed SPI histories")
    ids = sorted(histories)
    data = [tuple(histories[k]) for k in ids]
    if any(not isinstance(r, Record) for rows in data for r in rows):
        raise ValueError("invalid record")
    n = len(ids)
    full = (1 << n) - 1
    trials = data[0][0].trials
    if any(r.trials != trials for rows in data for r in rows):
        raise ValueError("incomparable qualification gates")

    groups = {}
    weight = {}
    for mask in range(1, full + 1):
        sample = [r for i, rows in enumerate(data) if mask & (1 << i) for r in rows]
        counts = Counter(
            trials if r.after == trials else (0 if binary else r.after) for r in sample
        )
        size = len(sample)
        groups[mask] = Forecast(
            (counts[trials] + 1) / (size + 2),
            fsum((r.after - r.before) / trials for r in sample) / size,
        )
        score = lgamma(mask.bit_count()) - lgamma(size + 2)
        for k, v in counts.items():
            prior = 1 if binary or k == trials else 1 / trials
            score += lgamma(prior + v) - lgamma(prior)
        weight[mask] = score

    @lru_cache(None)
    def normalizer(mask):
        if not mask:
            return 0.0
        pivot = mask & -mask
        sub = mask
        terms = []
        while sub:
            if pivot & sub:
                terms.append(weight[sub] + normalizer(mask ^ sub))
            sub = (sub - 1) & mask
        return logsum(terms)

    total = normalizer(full)
    # A block's marginal sums over all ways of partitioning its complement.
    probs = {m: exp(weight[m] + normalizer(full ^ m) - total) for m in weight}
    links = {}
    predictions = {"independent": {}, "pooled": {}, "adaptive": {}}
    for i, key in enumerate(ids):
        included = [m for m in groups if m & (1 << i)]
        z = fsum(probs[m] for m in included)
        if abs(1 - z) > 1e-8:
            raise ArithmeticError("partition mass")
        links[key] = {
            k: fsum(probs[m] for m in included if m & (1 << j)) / z
            for j, k in enumerate(ids)
        }
        predictions["independent"][key] = groups[1 << i]
        predictions["pooled"][key] = groups[full]
        predictions["adaptive"][key] = Forecast(
            fsum(probs[m] * groups[m].q for m in included) / z,
            fsum(probs[m] * groups[m].delta for m in included) / z,
        )
    return predictions, links
