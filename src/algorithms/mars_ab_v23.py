"""Blind acquisition controls and online evidence for the open-world comparison."""

from collections import Counter, defaultdict
import random, math
from src.algorithms.mars_growth_v21 import Learner
from src.algorithms.mars_timing_v22 import Timing

A_ARMS = ("random", "reset", "random_lib", "curious_lib", "original", "context")
B_ARMS = (
    "kecrl",
    "reuse",
    "eer",
    "progress",
    "budget",
    "information",
    "coverage",
    "random",
    "eager",
    "script",
    "one",
    "no_gain",
    "no_capacity",
    "no_cost",
    "independent",
    "all_share",
    "adaptive",
)


class BlindControl(Learner):
    """Uniform/novelty exploration, with identical v21 eligibility for library arms."""

    def __init__(self, m, j, seed, actions, arm):
        super().__init__(m, j, seed, actions, False)
        self.arm = arm
        self.draw = random.Random(seed + 10000000)

    def choose(self, o):
        if self.arm != "random":
            d = super().choose(o)
            if d["mode"] in ("check", "reuse", "orient"):
                return d
        if self.arm == "curious_lib":
            tile = o["adjacent"][o["facing"]]
            scores = {
                a: self.m.context[tile, a] + self.local[tuple(o["pos"]), a]
                for a in self.actions
            }
            best = min(scores.values())
            a = self.draw.choice([a for a, v in scores.items() if v == best])
        else:
            a = self.draw.choice(self.actions)
        return dict(mode="sample", a=a)


def blind(m, j, seed, actions, arm, samples, limit):
    assert arm in A_ARMS
    if arm in ("random", "random_lib", "curious_lib"):
        return BlindControl(m, j, seed, actions, arm)
    if arm == "context":
        return Timing(
            m,
            j,
            seed,
            actions,
            "trial" if j < 32 else "context",
            samples,
            seed + 7000000,
            limit,
        )
    return Learner(m, j, seed, actions)


class Risk:
    """Common post-hoc 24-tick risk readout. No evaluation labels enter fit."""

    def __init__(self):
        self.count = Counter()
        self.hit = Counter()

    @staticmethod
    def keys(o, action, t):
        yield ("base",)
        yield ("age", t // 40, *(x // 8 for x in o["pos"]))
        yield ("action", action)
        for tile in sorted(set(o["adjacent"])):
            yield ("near", tile)
        for k, v in enumerate(o["values"]):
            yield ("level", k, v)

    def add(self, o, action, t, y):
        for x in self.keys(o, action, t):
            self.count[x] += 1
            self.hit[x] += y

    def predict(self, o, action):
        keys = list(self.keys(o, action, 0))

        def rate(k, p=0.5, n=2):
            return (self.hit[k] + n * p) / (self.count[k] + n)

        base = rate(keys[0])
        age = rate(keys[1], base, 12)
        act = rate(keys[2], base, 12)
        harm = max([0.0] + [rate(k, base, 20) - base for k in keys[3:]])
        return [base, age, min(1.0, act + harm)]


class Evidence:
    """Count one transition per distinct world site and intervention."""

    def __init__(self):
        self.seen = set()
        self.count = Counter()
        self.hits = Counter()
        self.history = []

    def add(self, t, kind, tile, site, channels, source):
        key = (kind, tuple(site), tile)
        if key in self.seen or not channels:
            return
        self.seen.add(key)
        for field, y in channels.items():
            k = (kind, tile, field)
            self.count[k] += 1
            self.hits[k] += int(y)
            self.history.append([t, kind, tile, field, int(y), source, list(site)])

    def uncertainty(self, kind, tile):
        rows = [k for k in self.count if k[:2] == (kind, tile)]
        if not rows:
            return 1.0, 1.0, 1.0
        variances = []
        for k in rows:
            n = self.count[k] + 2
            p = (1 + self.hits[k]) / n
            variances.append(
                (
                    4 * p * (1 - p) / (n - 1),
                    4 * p * (1 - p) * 9 / (n + 1) ** 2,
                    2 / (n + 1),
                )
            )
        return tuple(sum(c) / len(c) for c in zip(*variances))


def practice_options(n_total, remaining, left, exposure, gain, err, arm, prior):
    """Costed truncated search. The prior is estimated only from earlier trials."""
    for depth in range(1, 1 + min(remaining, (left - 6) // 3)):
        q = prior * depth / remaining
        cost = 3 * sum(1 - prior * j / remaining for j in range(depth)) + 6 * q
        info = 0 if arm == "no_gain" else gain
        capacity = 0 if arm == "no_capacity" else exposure
        score = q * (0.6 * info + 0.4 * capacity) - (
            0.0 if arm == "no_cost" else 0.045 * cost
        )
        if arm == "eer":
            score = q * err / cost
        elif arm == "budget":
            score = q * exposure / cost
        elif arm == "progress":
            score = q / cost
        elif arm == "information":
            score = q * gain / cost
        elif arm == "coverage":
            score = q * exposure
        elif arm == "eager":
            score = 10.0
        yield dict(
            depth=depth, q=q, cost=cost, score=score, capacity=exposure, gain=gain
        )
        if arm in ("one", "eager", "random"):
            break


from collections import deque
from src.algorithms.mars_open_v17 import DELTAS
from src.algorithms.mars_life_v19 import adjacent, shift
from src.skills.mars_open_v17 import Skills
from src.knowledge.mars_return_v18 import CHANNELS


def survival(o, known):
    """Frozen common local routine. No inspection of the simulator or global map."""
    around = adjacent(o)
    inv = o["inventory"]

    def touch(direction):
        return "do" if o["facing"] == direction else "move_" + direction

    for d, v in around.items():
        if v in ("zombie", "skeleton"):
            return touch(d)
    for k in sorted(("food", "drink"), key=inv.get):
        if inv[k] >= 9:
            continue
        for d, v in around.items():
            if (k == "food" and v in ("cow", "ripe-plant")) or (
                k == "drink" and v == "water"
            ):
                return touch(d)
    if inv["energy"] <= 1 and min(inv["food"], inv["drink"]) > 0:
        return "sleep"
    if inv["drink"] <= 3 and "water" in known.values():
        start = tuple(o["pos"])
        queue = deque([(start, None, 0)])
        seen = {start}
        while queue:
            pos, first, dist = queue.popleft()
            for d in DELTAS:
                dst = shift(pos, d)
                tile = known.get(dst)
                if (
                    tile == "water"
                    and first
                    and around[first] in ("path", "grass", "sand")
                ):
                    return "move_" + first
                if dst not in seen and tile in ("path", "grass", "sand") and dist < 14:
                    seen.add(dst)
                    queue.append((dst, first or d, dist + 1))
    return None


def site(j, pos):
    # Skills.record expects a hashable coordinate, scoped to a particular map.
    return (j, *pos)


class Open:
    def __init__(self, seed, arm):
        assert arm in (*B_ARMS, "bare")
        self.arm = arm
        self.skills = Skills(seed, True)
        self.evidence = Evidence()
        self.walk = {}
        self.attempts = []
        self.first = {}
        self.steps = 0
        self.rng = random.Random(seed)

    def reset(self, j):
        self.j = j
        self.visits = Counter()
        self.known = {}
        self.seen = defaultdict(set)

    def prior(self, tile, fam, remaining):
        base = remaining / (len(self.skills.orders[fam]) + remaining)
        if self.arm in ("independent",):
            return base
        n = len(self.skills.orders[fam]) - remaining
        related = []
        for f, z, attempt, y in self.attempts:
            if z == tile or (self.arm != "all_share" and f != fam):
                continue
            if self.arm == "adaptive":
                a = self.evidence.uncertainty("do", tile)[0]
                b = self.evidence.uncertainty("do", z)[0]
                if abs(a - b) > 0.3 or self.walk.get(tile) != self.walk.get(z):
                    continue
            if attempt >= n:
                related.append(y)
        # One vote per related SPI for success with at most the remaining attempts.
        if not related:
            return base
        outcomes = {}
        for f, z, attempt, y in self.attempts:
            if z == tile or (self.arm != "all_share" and f != fam) or attempt < n:
                continue
            if self.arm == "adaptive" and (
                abs(
                    self.evidence.uncertainty("do", tile)[0]
                    - self.evidence.uncertainty("do", z)[0]
                )
                > 0.3
                or self.walk.get(tile) != self.walk.get(z)
            ):
                continue
            outcomes[f, z] = max(y, outcomes.get((f, z), 0))
        return (4 * base + sum(outcomes.values())) / (4 + len(outcomes))

    def choose(self, o, left):
        pos = tuple(o["pos"])
        self.visits[pos] += 1
        self.known[pos] = o["here"]
        for d, tile in adjacent(o).items():
            dst = shift(pos, d)
            self.known[dst] = tile
            self.seen[tile].add(dst)
        act = survival(o, self.known) if self.arm != "bare" else None
        if act:
            return dict(kind="care", actions=[act])
        arm = "kecrl" if self.arm == "bare" else self.arm
        options = []
        for d, tile in o["near"].items():
            if tile in ("edge", "occupied"):
                continue
            dst = shift(pos, d)
            sid = site(self.j, dst)
            mv = "move_" + d
            orient = [] if d == o["facing"] else [mv]
            novelty = 1 / (1 + self.visits[dst])

            def offer(kind, actions, score, **extra):
                if len(actions) <= left:
                    options.append(
                        dict(
                            kind=kind,
                            tile=tile,
                            direction=d,
                            dst=list(sid),
                            actions=actions,
                            score=score,
                            **extra,
                        )
                    )

            # Probes compete with travel and training using the same public signals.
            u, err, ig = self.evidence.uncertainty("do", tile)
            if ("do", sid, tile) not in self.evidence.seen:
                weight = err if arm == "eer" else ig if arm == "information" else u
                if arm in ("budget", "coverage", "progress", "no_gain"):
                    weight = 1.0 if arm == "budget" else novelty
                offer("probe", orient + ["do"], 0.32 * weight / (1 + len(orient)))
            if self.walk.get(tile, True):
                offer("walk", [mv], 0.30 if tile not in self.walk else 0.07 * novelty)
                continue
            if arm == "script" and tile in ("water", "tree"):
                actions = ["paddle_a", "paddle_b"] if tile == "water" else ["do", mv]
                offer("script", orient + actions, 0.16 * novelty)
            if arm in ("reuse", "script"):
                continue
            for fam, programs in self.skills.orders.items():
                s = self.skills.instantiate(tile, fam)
                program = s.frozen or (s.order[0] if s.order else ())
                if not program:
                    continue
                actions = orient + [mv if p == "advance" else p for p in program]
                details = dict(family=fam, program=list(program))
                if s.module:
                    offer("reuse", actions, 0.085 * novelty, **details)
                elif s.frozen:
                    if sid not in s.sites | s.checks:
                        offer("check", actions, 2.0, **details)
                else:
                    n = len(s.order)
                    gap = min(8, len(self.seen[tile] - self.visits.keys()))
                    forecast = self.prior(tile, fam, n)
                    # Observed blocked frontier is a proxy, no view past it.
                    est = max(
                        practice_options(
                            len(programs),
                            n,
                            left,
                            gap,
                            gap * u,
                            gap * err,
                            arm,
                            forecast,
                        ),
                        key=lambda z: z["score"],
                        default=None,
                    )
                    if est and est["score"] > 0:
                        offer("practice", actions, **est, **details)
        if not options:
            return dict(kind="wait", actions=["noop"])
        if arm == "random":
            return self.rng.choice(options)
        high = max(x["score"] for x in options)
        return self.rng.choice([x for x in options if x["score"] == high])

    def update(self, before, d, events):
        o = before
        for event in events:
            self.steps += 1
            a = event["request"]
            nxt = event["after"]
            if a == "do" or a.startswith("move_"):
                direction = o["facing"] if a == "do" else a[5:]
                tile = o["near"][direction]
                sid = site(self.j, shift(tuple(o["pos"]), direction))
                if tile not in ("edge", "occupied"):
                    inv = o["inventory"]
                    if a == "do":
                        fields = {
                            k: nxt["inventory"][k] > inv[k]
                            for k in CHANNELS
                            if inv[k] < 9
                        }
                        self.evidence.add(
                            self.steps, "do", tile, sid, fields, d["kind"]
                        )
                    else:
                        ok = nxt["pos"] != o["pos"] and not nxt["dead"]
                        self.evidence.add(
                            self.steps, "move", tile, sid, {"reach": ok}, d["kind"]
                        )
                        if not nxt["dead"]:
                            self.walk[tile] = ok
            o = nxt
        if "family" not in d:
            return {}
        success = (
            list(site(self.j, o["pos"])) == d["dst"]
            and not o["dead"]
            and len(events) == len(d["actions"])
        )
        fam, tile = d["family"], d["tile"]
        s = self.skills.trials[tile, fam]
        if d["kind"] == "practice":
            self.attempts.append(
                (fam, tile, len(self.skills.orders[fam]) - len(s.order), int(success))
            )
        module = self.skills.record(d, success)
        if module:
            self.first[fam, tile] = self.steps
        return dict(success=success, registered=module)
