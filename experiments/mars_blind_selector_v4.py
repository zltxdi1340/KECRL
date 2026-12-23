"""Opaque option selector. Importable without Mars, simulator code, or manifests."""

from dataclasses import dataclass
import random

OPTIONS = ("B", "C")
LEARNERS = ("pool", "axis", "outcome", "joint", "stay")
METHODS = ("just_A", "only_B", "only_C", "previous", "reverse", *LEARNERS)


@dataclass(frozen=True)
class Feedback:
    valid: bool
    steps: int


class Selector:
    def __init__(self, method, seed):
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.rng = random.Random(seed)
        self.history = {}
        self.last = {}
        self.frozen = False
        self.pending = None

    def key(self, axis, contact):
        if axis not in (0, 1) or type(contact) is not bool:
            raise ValueError("malformed public observation")
        return (
            axis if self.method in ("joint", "axis", "stay") else None,
            contact if self.method in ("joint", "outcome", "stay") else None,
        )

    def counts(self, axis, contact, option):
        return self.history.get((self.key(axis, contact), option), (0, 0, 0))

    def forecast(self, axis, contact, option):
        n, hits, steps = self.counts(axis, contact, option)
        return (hits + 1) / (n + 2), steps / n if n else 9

    def dependency(self, axis, option):
        return (
            self.forecast(axis, True, option)[0] - self.forecast(axis, False, option)[0]
        )

    def freeze(self):
        if self.pending is not None:
            raise RuntimeError("missing selected feedback")
        self.frozen = True

    def choose(self, axis, observed, price=None):
        if self.pending is not None:
            raise RuntimeError("pending feedback")
        if observed not in (None, 0, 1):
            raise ValueError(observed)
        contact = observed is not None
        key = self.key(axis, contact)
        if self.method == "just_A" or observed == 1:
            return None
        if price is not None:
            if not self.frozen or self.method != "joint":
                raise ValueError(
                    "Only frozen joint forecasts support optional stopping"
                )
            gain = 0.25 if contact else 1 / 18
            scores = {
                a: gain * p - price * c
                for a in OPTIONS
                for p, c in [self.forecast(axis, contact, a)]
            }
            if max(scores.values()) <= 0:
                return None
            return max(OPTIONS, key=scores.get)
        if self.method in ("previous", "reverse"):
            return OPTIONS[int((self.method == "previous") != contact)]
        if self.method.startswith("only_"):
            return self.method[-1]
        tie = self.rng.choice(OPTIONS)
        if self.method == "stay":
            a = self.last.get(key, tie)
        else:
            n = [self.counts(axis, contact, a)[0] for a in OPTIONS]
            scores = [self.forecast(axis, contact, a)[0] for a in OPTIONS]
            if not self.frozen and min(n) < 2:
                scores = [-v for v in n]
            a = tie if scores[0] == scores[1] else OPTIONS[int(scores[1] > scores[0])]
        if not self.frozen:
            self.pending = (key, a)
        return a

    def update(self, option, feedback):
        if self.frozen or self.pending is None or self.pending[1] != option:
            raise RuntimeError("not the selected training observation")
        if (
            type(feedback) is not Feedback
            or type(feedback.valid) is not bool
            or type(feedback.steps) is not int
            or not 0 <= feedback.steps <= 9
        ):
            raise ValueError(feedback)
        key = self.pending[0]
        n, h, t = self.history.get(self.pending, (0, 0, 0))
        self.history[self.pending] = (
            n + 1,
            h + int(feedback.valid),
            t + feedback.steps,
        )
        self.last[key] = option if feedback.valid else ("B" if option == "C" else "C")
        self.pending = None
