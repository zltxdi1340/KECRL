"""Mars B. Shared feasible choices, separate ranking and explicit negative controls."""

import math
import random
from functools import lru_cache
from itertools import product
from src.algorithms.mars_ab_v23 import Evidence, practice_options, site, survival
from src.algorithms.mars_life_v19 import adjacent, shift
from src.algorithms.mars_value_v24 import ValueOpen, SWITCHES

PRIMARY = ("reuse", "eer", "information")
CORE = ("joint", *PRIMARY, "count_base", "brier", "rate", "no_use")
EXTRA = (
    "fixed",
    "develop",
    "use",
    "geometry",
    "count",
    "no_capacity",
    "no_gain",
    "no_cost",
    "one",
    "count_joint",
    "epig",
    "ees",
    "budget",
    "random",
    "novelty",
    "eager",
    "progress",
    "script",
    "no_contact",
    "no_propulsion",
    "independent",
    "all_share",
    "adaptive",
)
ARMS = CORE + EXTRA
# Probabilities in thousandths. Draws are shared across calibration grid points.
GRID = (0, 2, 5, 8, 11, 15, 20, 30, 50)
GRID_ARMS = tuple(f"rate_{p}" for p in GRID)


@lru_cache(maxsize=16384)
def predictive_mi(n, h):
    if not 0 <= h <= n:
        raise ValueError("invalid posterior")

    def entropy(x):
        return -x * math.log(x) - (1 - x) * math.log1p(-x)

    p = (h + 1) / (n + 2)
    return (
        entropy(p)
        - p * entropy((h + 2) / (n + 3))
        - (1 - p) * entropy((h + 1) / (n + 3))
    )


class LocalMetric(Evidence):
    """Only replace the residual in the access estimate. Probes keep their score."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def uncertainty(self, kind, tile):
        u, e, g = super().uncertainty(kind, tile)
        rows = [k for k in self.count if k[:2] == (kind, tile)]
        if rows:
            e = sum(
                (
                    9 / (self.count[k] + 3) ** 2
                    if self.mode == "count"
                    else predictive_mi(self.count[k], self.hits[k])
                    / predictive_mi(0, 0)
                )
                for k in rows
            ) / len(rows)
        return u, e, g


def allocation(projects, left):
    """Local exact allocation over visible, mutually exclusive solutions per tile.

    Each entry is (family, depth, probability, number of distinct blocked sites).
    Reserve the full worst-case verification cost, replan after one actual trial.
    """
    best = (0.0, 0)
    plan = ()
    for choices in product(*([None] + xs for xs in projects.values())):
        active = [(tile, opt) for tile, opt in zip(projects, choices) if opt]
        cost = sum(3 * opt[1] + 6 for _, opt in active)
        if cost > left:
            continue
        value = sum(opt[2] * opt[3] for _, opt in active)
        if (value, -cost) > best:
            best = (value, -cost)
            plan = tuple((z, *opt[:2]) for z, opt in active)
    return plan


class Selector(ValueOpen):
    def __init__(self, seed, arm, rate=None):
        if arm not in (*ARMS, *GRID_ARMS, "bare"):
            raise ValueError(arm)
        if arm in GRID_ARMS:
            rate = int(arm.split("_")[1])
            arm = "rate"
        if arm == "rate" and rate not in GRID:
            raise ValueError("rate must be fixed by calibration")
        self.rule = arm
        self.coin_seed = seed
        self.rate = rate
        develop, use = SWITCHES.get(arm, (True, True))
        if arm in ("eer", "information"):
            develop = use = False
        super().__init__(seed, develop, use, arm == "geometry")
        if arm in ("independent", "adaptive", "all_share"):
            self.arm = arm
        if arm in ("count", "epig"):
            self.evidence = LocalMetric(arm)

    def estimate(self, tile, fam, programs, s, left, f, u, err):
        rule = self.rule
        n = len(s.order)
        prior = self.prior(tile, fam, n)
        gap = min(8, len(self.seen[tile] - self.visits.keys()))
        cap, gain = (f["capacity"], f["gain"]) if self.develop else (gap, gap * u)
        style = (
            rule
            if rule
            in (
                "no_capacity",
                "no_gain",
                "no_cost",
                "one",
                "eer",
                "information",
                "eager",
            )
            else "kecrl"
        )
        if rule in ("brier", "epig"):
            cap = gain  # 0.6G + 0.4G, maintain the original scale
        estimates = list(
            practice_options(len(programs), n, left, cap, gain, gap * err, style, prior)
        )
        if not estimates:
            return None
        if rule in ("ees", "progress"):
            estimates = estimates[:1]
        est = max(estimates, key=lambda x: x["score"])
        if rule in ("ees", "budget"):
            opportunities = len(f["sites"])
            for x in estimates:
                x["score"] = x["q"] * opportunities / max(1, self.total_sites)
            est = max(estimates, key=lambda x: x["score"])
            if (
                rule == "budget"
                and opportunities
                and not any(row[0] == fam for row in self.projects.get(tile, ()))
            ):
                self.projects.setdefault(tile, []).extend(
                    (fam, x["depth"], x["q"], opportunities) for x in estimates
                )
        if rule == "progress":
            # Disjoint windows over previous attempts within this family.
            outcomes = [v for a, _, _, v in self.attempts if a == fam]
            est["score"] = (
                abs(sum(outcomes[-3:]) - sum(outcomes[-6:-3])) / 3
                if len(outcomes) >= 6
                else est["q"]
            )
            est["cold"] = len(outcomes) < 6
        return est

    def forecasts(self, tiles):
        self.total_sites = 0
        forecasts = {}
        for z in sorted(tiles):
            targets = {p for p in self.seen[z] - self.visits.keys() if self.raw[p] == z}
            if any(
                t.module for (tile, _), t in self.skills.trials.items() if tile == z
            ):
                targets = set()
            f = self.demand(z, targets) if self.develop else {}
            f["sites"] = targets
            self.total_sites += len(targets)
            forecasts[z] = f
        return forecasts

    def rank(self, hard, left):
        rule = self.rule
        active = [x for x in hard if x["score"] > 0]
        checks = [x for x in hard if x["kind"] == "check"]
        if rule == "random":
            active = checks or hard
        elif rule == "novelty":
            active = checks or hard
            for x in active:
                x["score"] = 1 / (1 + self.visits[tuple(x["dst"][1:])])
        elif rule == "budget":
            plan = allocation(self.projects, left)
            self.menu["plan"] = [list(x) for x in plan]
            self.menu["projects"] = len(self.projects)
            # If only a shorter project fits the joint allocation, use that
            # depth for all equivalent first actions at this material.
            for x in active:
                if x["kind"] != "practice":
                    continue
                for z, fam, depth in plan:
                    if (z, fam) == (x["tile"], x["family"]):
                        factor = x["q"] / x["depth"]
                        x["score"] *= depth / x["depth"]
                        x["depth"] = depth
                        x["q"] = factor * depth
                        x["cost"] = (
                            3 * sum(1 - factor * j for j in range(depth)) + 6 * x["q"]
                        )
            active = [
                x
                for x in active
                if x["kind"] != "practice"
                or (x["tile"], x["family"], x["depth"]) in plan
            ]
        elif rule in ("rate", "no_use"):
            active = [x for x in active if x["kind"] != "reuse"]
            calls = [x for x in hard if x["kind"] == "reuse"]
            if rule == "rate" and calls and not checks:
                draw = random.Random(f"rate/{self.coin_seed}/{self.steps}").randrange(
                    1000
                )
                self.menu["draw"] = draw
                if draw < self.rate:
                    active = calls
        self.menu["keep"] = [i for i, x in enumerate(hard) if x in active]
        if not active:
            return dict(kind="wait", actions=["noop"])
        if rule == "random":
            return self.rng.choice(active)
        high = max(x["score"] for x in active)
        return self.rng.choice([x for x in active if x["score"] == high])

    def choose(self, o, left):
        rule = self.rule
        pos = tuple(o["pos"])
        self.visits[pos] += 1
        self.known[pos] = self.raw[pos] = o["here"]
        for d, tile in adjacent(o).items():
            dst = shift(pos, d)
            self.known[dst] = tile
            self.raw[dst] = o["near"][d]
            self.seen[tile].add(dst)
        visible = {z for z in o["near"].values() if z not in ("edge", "occupied")}
        self.materials.update(visible)
        self.menu = dict(hard=[], keep=[])
        act = None if rule == "bare" else survival(o, self.known)
        if act:
            return dict(kind="care", actions=[act])
        hard, values = [], []
        self.projects = {}
        bare = rule in ("reuse", "count_base", "script")
        forecasts = self.forecasts(
            set() if bare else {z for z in visible if self.walk.get(z) is False}
        )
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
                    hard.append(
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

            u, err, ig = self.evidence.uncertainty("do", tile)
            if (not orient or not self.walk.get(tile, True)) and (
                "do",
                sid,
                tile,
            ) not in self.evidence.seen:
                w = (
                    ig
                    if rule in ("information", "count_base", "count_joint")
                    else err if rule == "eer" else u
                )
                offer("probe", orient + ["do"], 0.32 * w / (1 + len(orient)))
            if self.walk.get(tile, True):
                offer("walk", [mv], 0.30 if tile not in self.walk else 0.07 * novelty)
                continue
            if rule == "script" and tile in ("tree", "water"):
                offer(
                    "script",
                    orient
                    + (["do", mv] if tile == "tree" else ["paddle_a", "paddle_b"]),
                    0.16 * novelty,
                )
            if bare:
                continue
            for fam, programs in self.skills.orders.items():
                if rule == "no_" + fam:
                    continue
                s = self.skills.instantiate(tile, fam)
                program = s.frozen or (s.order[0] if s.order else ())
                if not program:
                    continue
                actions = orient + [mv if p == "advance" else p for p in program]
                details = dict(family=fam, program=list(program))
                if s.module:
                    if len(actions) > left:
                        continue
                    v = self.demand(tile, {dst})
                    unit = 0.32 / len(actions)
                    score = (
                        unit * v["need"]
                        if self.use and rule != "rate"
                        else 0.085 * novelty
                    )
                    values.append(
                        dict(
                            pair=fam + "/" + tile,
                            direction=d,
                            score=score,
                            ceiling=unit,
                            legacy=0.085 * novelty,
                            **v,
                        )
                    )
                    offer("reuse", actions, score, **details)
                elif s.frozen:
                    if sid not in s.sites | s.checks:
                        offer("check", actions, 2.0, **details)
                else:
                    est = self.estimate(
                        tile, fam, programs, s, left, forecasts[tile], u, err
                    )
                    if est:
                        offer("practice", actions, **est, **details)
        decision = self.rank(hard, left)
        self.menu["hard"] = [
            [x["kind"], x["direction"], x.get("family"), x["score"]] for x in hard
        ]
        if values:
            decision["values"] = values
            decision["outside"] = max(
                (x["score"] for x in hard if x["kind"] != "reuse"), default=0.0
            )
        return decision
