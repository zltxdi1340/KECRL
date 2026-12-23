"""A deterministic contextual bandit trained on one-step contract feedback."""

from random import Random
from src.environments.mars_schema_v10 import MOVES


def local(observed, target):
    # Use the sole axial landmark as an orientation reference, regardless of label.
    ((x, y),) = [p for p, m in observed.items() if m != "grass" and 0 in p]
    ((a, b),) = [p for p, m in observed.items() if m == target]
    context = (a * x + b * y, b * x - a * y)
    if context not in ((1, 0), (-1, -1), (-1, 1)):
        raise ValueError("unsupported visible layout")
    return str(context), (x, y)


class Position:
    def __init__(self, seed):
        rng = Random(seed)
        self.order = {
            str(c): rng.sample(list(MOVES), 4) for c in ((1, 0), (-1, -1), (-1, 1))
        }

    def choose(self, observed, target):
        key, (x, y) = local(observed, target)
        a, b = MOVES[self.order[key][0]]
        return key, next(
            k for k, p in MOVES.items() if p == (a * x - b * y, a * y + b * x)
        )

    def update(self, key, hit):
        if type(hit) is not bool:
            raise ValueError("missing feedback")
        if not hit:
            row = self.order[key]
            row.append(row.pop(0))
