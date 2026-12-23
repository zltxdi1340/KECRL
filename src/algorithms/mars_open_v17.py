"""Online local exploration. No world object, map, future tasks or rewards."""

from collections import Counter, defaultdict
import random
from src.skills.mars_open_v17 import Skills

DELTAS = {"right": (1, 0), "down": (0, 1), "left": (-1, 0), "up": (0, -1)}
ARMS = ("multi", "one", "no_gain", "eager", "native")


def offers(m, remaining, gap, left, arm):
    # Working prior: mass 1/2 on no solution and 1/(2m) per single solution.
    denom = m + remaining
    for n in range(1, 1 + min(remaining, (left - 6) // 3)):
        q = n / denom
        cost = 3 * sum(1 - j / denom for j in range(n)) + 6 * q
        score = (0 if arm == "no_gain" else 0.4) * q * gap - 0.045 * cost
        if arm == "eager":
            score = 0.8
        yield dict(n=n, q=q, cost=cost, gap=gap, score=score)
        if arm in ("one", "eager"):
            break


class Explorer:
    def __init__(self, seed, arm):
        if arm not in ARMS:
            raise ValueError(arm)
        self.arm = arm
        self.skills = Skills(seed, arm != "native")
        self.rng = random.Random(seed)
        self.visits = Counter()
        self.walk = {}
        self.seen = defaultdict(set)

    def observe(self, obs):
        x, y = obs["pos"]
        for d, (dx, dy) in DELTAS.items():
            tile = obs["near"][d]
            if tile not in ("edge", "occupied"):
                self.seen[tile].add((x + dx, y + dy))

    def decide(self, obs, left):
        assert not obs["dead"] and left > 0
        self.observe(obs)
        x, y = obs["pos"]
        self.visits[x, y] += 1
        choices = []
        for d, (dx, dy) in DELTAS.items():
            tile = obs["near"][d]
            if tile in ("edge", "occupied"):
                continue
            dst = (x + dx, y + dy)
            base = dict(tile=tile, dst=list(dst), direction=d)
            step = "move_" + d
            visits = self.visits[dst]
            explore = 0.07 if not visits else 0.02 / (1 + visits)
            if self.walk.get(tile, True):
                score = explore if tile in self.walk else 0.30
                choices.append(dict(**base, kind="walk", actions=[step], score=score))
                continue
            gap = len(self.seen[tile] - self.visits.keys())
            states = {f: self.skills.instantiate(tile, f) for f in self.skills.orders}
            pending = any(s.frozen for s in states.values())
            for f, s in states.items():
                if s.module:
                    kind, estimate = "reuse", dict(score=explore)
                elif s.frozen:
                    if dst in s.sites | s.checks:
                        continue
                    kind, estimate = "check", dict(score=1.0)
                elif pending:
                    continue
                else:
                    kind = "practice"
                    estimate = max(
                        offers(
                            len(self.skills.orders[f]),
                            len(s.order),
                            gap,
                            left,
                            self.arm,
                        ),
                        key=lambda o: o["score"],
                        default=None,
                    )
                    if not estimate or estimate["score"] <= 0:
                        continue
                program = s.frozen or s.order[0]
                actions = ([step] if d != obs["facing"] else []) + [
                    step if a == "advance" else a for a in program
                ]
                if len(actions) <= left:
                    choices.append(
                        dict(
                            **base,
                            kind=kind,
                            family=f,
                            program=list(program),
                            actions=actions,
                            **estimate,
                        )
                    )
        if not choices:
            return dict(kind="wait", actions=["noop"], score=0)
        best = max(c["score"] for c in choices)
        return self.rng.choice([c for c in choices if c["score"] == best])

    def update(self, decision, events):
        for event in events:
            self.observe(event["after"])
        last = events[-1]["after"]
        kind = decision["kind"]
        success = (
            last["pos"] == decision.get("dst")
            and not last["dead"]
            and len(events) == len(decision["actions"])
        )
        module = None
        if kind == "walk" and not last["dead"]:
            self.walk[decision["tile"]] = success
        elif kind in ("practice", "check", "reuse"):
            module = self.skills.record(decision, success)
        return dict(success=success, registered=module)
