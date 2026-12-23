"""Partial feedback replay. The chooser sees only two binary signals and its own outcome."""

from collections import defaultdict, deque
import random

POLICIES = ("fixed0", "fixed1", "first", "cumulative", "recent")


class Choice:
    def __init__(self, name, seed):
        assert name in POLICIES
        self.name = name
        self.rng = random.Random(seed)
        limit = 8 if name == "recent" else None
        self.memory = defaultdict(lambda: deque(maxlen=limit))
        self.winner = {}

    def choose(self, context):
        if self.name.startswith("fixed"):
            return int(self.name[-1])
        if self.name == "first":
            if context in self.winner:
                return self.winner[context]
            return self.rng.randrange(2)
        if self.rng.random() < 0.1:
            return self.rng.randrange(2)
        scores = []
        for arm in (0, 1):
            hist = self.memory[context, arm]
            scores.append((1 + sum(hist)) / (2 + len(hist)))
        return self.rng.choice([i for i, s in enumerate(scores) if s == max(scores)])

    def update(self, context, action, y):
        if self.name == "first" and y:
            self.winner.setdefault(context, action)
        if self.name in ("recent", "cumulative"):
            self.memory[context, action].append(y)


def replay(rows, binding, name, seed):
    policy = Choice(name, seed)
    log = []
    for row in rows:
        context = (row["A"]["success"], row["B"]["first_wood"])
        assert row["C"]["first_wood"] == context[1]
        a = policy.choose(context)
        key = "B" if a == binding else "C"
        picked = row[key]
        policy.update(context, a, int(picked["success"]))
        log.append(
            dict(
                action=a,
                route=key,
                wood=context[1],
                contact=context[0],
                y=int(picked["success"]),
                steps=len(row["A"]["actions"]) + len(picked["actions"]),
            )
        )
    return log
