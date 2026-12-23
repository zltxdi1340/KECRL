"""Learners receive only public context, selected execution and a version event."""

from collections import defaultdict
from dataclasses import dataclass
from random import Random

NAMES = (
    "keep",
    "recent",
    "first",
    "global",
    "reset",
    "switch",
    "passable",
    "compose",
    "untimed",
    "select",
    "budget_rule",
)


@dataclass(frozen=True)
class Outcome:
    hit: bool
    cost: int
    called: bool


def estimate(arrivals, tails, timed=True):
    if not arrivals or not tails:
        raise ValueError("missing evidence")
    return sum(
        t.hit and d is not None and (not timed or t.cost + d <= 9)
        for t in tails
        for d in arrivals
    ) / (len(tails) * len(arrivals))


class Selector:
    def __init__(self, name, seed):
        if name not in NAMES:
            raise ValueError(name)
        self.name = name
        self.seed = seed
        self.history = defaultdict(list)
        self.prior = {}
        self.forced = {}
        self.override = {}
        self.winner = {}
        self.pending = None
        self.i = 0
        self.event = False

    def score(self, key):
        rows = self.history.get(key, [])
        if self.name == "recent":
            rows = rows[-8:]
        w, n = self.prior.get(key, (0, 0))
        return (1 + w + sum(o.hit for o in rows)) / (2 + n + len(rows))

    def practice(self, changed, arrivals):
        if self.pending or self.event or len(arrivals) != 32:
            raise ValueError("invalid event")
        self.event = True
        if not changed:
            return
        if self.name == "global":
            self.history.clear()
            return
        for (context, a), rows in list(self.history.items()):
            if not any(x.called for x in rows):
                continue
            key = context, a
            tails = self.history[(context[0], 1), a]
            alternate = self.history[(context[0], 1), 1 - a]
            if self.name in ("switch", "passable", "budget_rule"):
                prefer = True
                if self.name != "switch":
                    prefer = any(x.hit for x in tails)
                if self.name == "budget_rule" and prefer:
                    prefer = any(x.hit and x.cost <= 5 for x in tails) or not any(
                        x.hit for x in alternate
                    )
                self.override[context] = a if prefer else 1 - a
            elif self.name == "reset":
                self.history[key] = []
                self.forced[context] = (a, 4)
            elif self.name in ("select", "compose", "untimed"):
                p = estimate(arrivals, tails, self.name != "untimed")
                self.history[key] = []
                self.prior[key] = (8 * p, 8)
                # Optimistic bound after four possible successful validations.
                if (
                    self.name != "compose"
                    and p > 0
                    and (5 + 8 * p) / 14 >= self.score((context, 1 - a))
                ):
                    self.forced[context] = (a, 4)

    def choose(self, context):
        if self.pending is not None:
            raise ValueError("missing outcome")
        rand = Random(self.seed + 17 * self.i)
        tie = rand.randrange(2)
        attempt = False
        if self.i < 24:
            a = (self.i // 6) % 2
        elif context in self.override:
            a = self.override[context]
        elif self.forced.get(context, (0, 0))[1]:
            a, n = self.forced[context]
            self.forced[context] = (a, n - 1)
            attempt = True
        elif self.name == "first":
            a = self.winner.get(context, tie)
        elif self.name == "recent" and rand.random() < 0.1:
            a = tie
        else:
            u, v = [self.score((context, k)) for k in (0, 1)]
            a = tie if u == v else int(v > u)
        self.pending = (context, a)
        return a, attempt

    def feedback(self, outcome):
        if self.pending is None or type(outcome) is not Outcome:
            raise ValueError("invalid feedback")
        if not 0 <= outcome.cost <= 9:
            raise ValueError("invalid cost")
        c, a = self.pending
        self.history[c, a].append(outcome)
        if outcome.hit:
            self.winner.setdefault(c, a)
        self.pending = None
        self.i += 1
