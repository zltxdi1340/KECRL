"""Randomized reuse opportunities and an anonymous, finite-horizon comparison."""

from collections import deque
from copy import copy
import random
from math import exp
from src.algorithms.mars_growth_v21 import ANY, Learner

HORIZON = 24
ARMS = ("original", "off", "spaced", "pooled", "context")


def outcome(before, events, gate):
    """Charge a fixed horizon, including unobserved time after terminal failure."""
    assert 0 < len(events) <= HORIZON
    assert len(events) == HORIZON or events[-1]["terminal"]
    assert not any(o["terminal"] for o in events[:-1])
    h, k = gate["h"], gate["k"]
    last = events[-1]
    end = 0 if last["terminal"] else last["values"][h]
    alive = len(events) - int(last["terminal"])
    delta = (end - before["values"][h]) / gate["scale"]
    return dict(
        alive=alive,
        delta=delta,
        utility=alive / HORIZON + delta,
        forced=sum(o["busy"] for o in [before, *events[:-1]]),
        dead=last["terminal"],
        target_delta=last["values"][k] - before["values"][k],
    )


def estimates(samples, spi, h, x, contextual):
    """Equal prior weight of four global observations per action."""
    totals = [[0, 0.0, 0.0, 0.0] for _ in range(2)]
    for s in samples:
        if s["spi"] != spi or s["h"] != h:
            continue
        t = totals[int(s["now"])]
        y = s["result"]["utility"]
        t[0] += 1
        t[1] += y
        if contextual:
            dist = sum((a - b) ** 2 for a, b in zip(x, s["x"], strict=True))
            weight = exp(-dist / 0.32)
            t[2] += weight
            t[3] += weight * y
    return [(4 * sy / n + wy) / (4 + w) if n >= 4 else None for n, sy, w, wy in totals]


class Timing(Learner):
    def __init__(self, memory, life, seed, actions, arm, trials, coin, limit):
        super().__init__(memory, life, seed, actions)
        assert arm in (*ARMS, "trial")
        self.arm = arm
        self.trials = trials
        self.coin = random.Random(coin)
        self.limit = limit
        self.elapsed = self.until = 0
        self.recent = deque(maxlen=8)
        self.gates = []

    def filtered(self, o):
        # Hide only automatic reuse. Unqualified checks and exploration stay live.
        fx = self.m.fx
        proxy = copy(fx)
        proxy.live = {
            key: s
            for key, s in fx.live.items()
            if not (s["module"] and s["token"] == ANY)
        }
        self.m.fx = proxy
        try:
            return super().choose(o)
        finally:
            self.m.fx = fx

    def choose(self, o):
        if self.arm == "original":
            return super().choose(o)
        h = self.m.terminal_index
        if (
            self.arm == "off"
            or self.elapsed < self.until
            or h is None
            or self.elapsed + HORIZON > self.limit
        ):
            return self.filtered(o)
        state = self.rng.getstate()
        d = super().choose(o)
        if d["mode"] != "reuse" or d["token"] != ANY:
            return d
        k = d["k"]
        scale = max(1, self.initial[h])
        x = [
            o["values"][h] / scale,
            o["values"][k] / max(1, self.initial[k]),
            min(1, max(self.m.risk(v) for v in o["adjacent"]) * 10),
            min(1, sum(max(0, a[h] - b[h]) for a, b in self.recent) / scale * 3),
            self.elapsed / self.limit,
        ]
        values = None
        if self.arm == "trial":
            now = self.coin.random() < 0.5
        elif self.arm == "spaced":
            now = True
        else:
            values = estimates(self.trials, d["spi"], h, x, self.arm == "context")
            now = None not in values and values[1] > values[0]
        self.gates.append(
            dict(
                t=self.elapsed,
                spi=d["spi"],
                h=h,
                k=k,
                scale=scale,
                x=x,
                values=values,
                now=now,
            )
        )
        self.until = self.elapsed + HORIZON
        if now:
            return d
        # Re-run the base choice with exactly the pre-choice RNG and visit count.
        self.rng.setstate(state)
        self.visits[tuple(o["pos"])] -= 1
        return self.filtered(o)

    def learn(self, o, d, events):
        prev = o
        for obs in events:
            self.recent.append((prev["values"], obs["values"]))
            prev = obs
        self.elapsed += len(events)
        return super().learn(o, d, events)

    def finish(self, initial, records):
        stream = [initial] + [o for row in records for o in row["events"]]
        assert len(stream) == self.elapsed + 1
        for gate in self.gates:
            t = gate["t"]
            gate["result"] = outcome(stream[t], stream[t + 1 : t + 1 + HORIZON], gate)
        return self.gates
