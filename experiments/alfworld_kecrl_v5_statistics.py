"""Versioned Beta evidence gates for the ALFWorld v5 protocol."""

from collections import Counter
from dataclasses import dataclass, field

from scipy.special import betaincinv

from src.knowledge.statistics_v2 import AtomicPropositionV2


CONFIDENCE, MIN_EVIDENCE, CONFIRM, REJECT = .95, 6, .55, .45


def exact_interval(support, counterevidence, confidence=CONFIDENCE):
    tails = (1-confidence)/2
    lo, hi = betaincinv(support+1, counterevidence+1, [tails, 1-tails])
    return float(lo), float(hi)


def interval_status(interval, n):
    if n < MIN_EVIDENCE:
        return "testing"
    if interval[0] >= CONFIRM:
        return "confirmed"
    if interval[1] <= REJECT:
        return "rejected"
    return "testing"


def compare_intervals():
    rows = []
    for total in (0, 2, 4, 6, 8, 12, 20, 60):
        for support in range(total+1):
            opposing = total-support
            legacy = AtomicPropositionV2(proposition_id="open_optional", alpha_0=1., beta_0=1.,
                                          support=support, counterevidence=opposing).interval()
            approximate = legacy["lower"], legacy["upper"]
            exact = exact_interval(support, opposing)
            rows.append(dict(n=total, support=support, exact=exact, legacy=approximate,
                             max_endpoint_error=max(abs(a-b) for a,b in zip(exact,approximate)),
                             exact_status=interval_status(exact,total), legacy_status=interval_status(approximate,total)))
    return rows


@dataclass
class Posterior:
    counts: Counter = field(default_factory=Counter)
    floors: set = field(default_factory=set)

    def record(self, value, floor):
        if value != "bottom" and (type(value) is not int or value not in (0, 1)):
            raise ValueError("invalid evidence")
        if floor in self.floors:
            return
        self.counts[value] += 1
        if value != "bottom":
            self.floors.add(floor)

    def snapshot(self):
        successes, failures = self.counts[1], self.counts[0]
        interval = exact_interval(successes,failures)
        return dict(support=successes, counterevidence=failures, undecided=self.counts["bottom"],
                    interval=interval, status=interval_status(interval, successes+failures))


def sign_flip_lower_bound(seeds, comparisons):
    return min(1., comparisons * 2 / 2**seeds)
