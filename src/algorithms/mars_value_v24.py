"""Decision-time value of access in Mars. No simulator, panel, or answer key."""

from collections import Counter, defaultdict
from src.algorithms.mars_ab_v23 import (
    Open,
    DELTAS,
    adjacent,
    shift,
    site,
    practice_options,
    survival,
)
from src.algorithms.mars_probe_v231 import BoundOpen

SWITCHES = {
    "fixed": (False, False),
    "develop": (True, False),
    "use": (False, True),
    "joint": (True, True),
}
ARMS = (*SWITCHES, "geometry", "reuse", "eer", "information")


def controller(seed, arm):
    if arm == "geometry":
        return ValueOpen(seed, mask=True)
    if arm in SWITCHES:
        return ValueOpen(seed, *SWITCHES[arm])
    if arm not in ARMS:
        raise ValueError(arm)
    return BoundOpen(seed, arm)


class ValueOpen(Open):
    """v23.1 candidate set for KECRL, with two independently switched valuations."""

    def __init__(self, seed, develop=True, use=True, mask=False):
        super().__init__(seed, "kecrl")
        self.mask = mask
        self.materials = set()
        self.develop, self.use = develop, use
        # Conditional frequencies of newly revealed neighbors after actual access.
        self.beyond = defaultdict(Counter)

    def reset(self, j):
        super().reset(j)
        self.revealed = set()
        self.raw = {}

    def update(self, before, d, events):
        result = super().update(before, d, events)
        if result.get("success"):
            after = events[-1]["after"]
            for direction, tile in after["near"].items():
                p = shift(tuple(after["pos"]), direction)
                if (
                    tile not in ("edge", "occupied")
                    and p not in self.raw
                    and p not in self.revealed
                ):
                    self.beyond[d["tile"]][tile] += 1
                    self.revealed.add(p)
        return result

    def residual(self, tile, at=None):
        # Largest expected reduction of posterior mean squared error (normalized
        # to one at Beta(1,1)). A spent site cannot supply another observation.
        return max(
            (
                1.0 if self.mask else self.evidence.uncertainty(k, tile)[1]
                for k in ("move", "do")
                if at is None or (k, site(self.j, at), tile) not in self.evidence.seen
            ),
            default=0.0,
        )

    def demand(self, tile, targets):
        """Each downstream coordinate is counted at most once, even for a long bank."""
        neighbors = {shift(p, d) for p in targets for d in DELTAS}
        histogram = self.beyond[tile]
        # Pool the observed vocabulary until this route has its own examples.
        prior = (1.0 + sum(self.residual(z) for z in sorted(self.materials))) / (
            1 + len(self.materials)
        )
        frontier = (
            prior + sum(n * self.residual(z) for z, n in sorted(histogram.items()))
        ) / (1 + sum(histogram.values()))
        hidden = neighbors - self.raw.keys()
        # Remembered open questions are possible interventions from the target.
        best, question, location = 0.0, None, None
        for p in sorted(neighbors - hidden - self.visits.keys()):
            z = self.raw[p]
            if z in ("occupied", "edge"):
                continue
            need = self.residual(z, p)
            if need > best:
                best, question, location = need, z, list(p)
        # Up to three unseen neighbors per arrival. No look past an obstacle.
        potential = len(hidden) / 3
        return dict(
            need=max(best, frontier if hidden else 0.0),
            known=best,
            question=question,
            location=location,
            hidden=len(hidden),
            frontier=frontier,
            gain=min(8.0, best + potential * frontier),
            capacity=min(8.0, potential),
        )

    def choose(self, o, left):
        pos = tuple(o["pos"])
        self.visits[pos] += 1
        self.known[pos] = self.raw[pos] = o["here"]
        for d, tile in adjacent(o).items():
            dst = shift(pos, d)
            self.known[dst] = tile
            self.raw[dst] = o["near"][d]
            self.seen[tile].add(dst)
        self.materials.update(
            z for z in o["near"].values() if z not in ("edge", "occupied")
        )
        act = survival(o, self.known)
        if act:
            return dict(kind="care", actions=[act])
        options, values, forecasts = [], [], {}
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

            u, err, _ = self.evidence.uncertainty("do", tile)
            if (not orient or not self.walk.get(tile, True)) and (
                "do",
                sid,
                tile,
            ) not in self.evidence.seen:
                offer("probe", orient + ["do"], 0.32 * u / (1 + len(orient)))
            if self.walk.get(tile, True):
                offer("walk", [mv], 0.30 if tile not in self.walk else 0.07 * novelty)
                continue
            for fam, programs in self.skills.orders.items():
                s = self.skills.instantiate(tile, fam)
                program = s.frozen or (s.order[0] if s.order else ())
                if not program:
                    continue
                actions = orient + [mv if p == "advance" else p for p in program]
                details = dict(family=fam, program=list(program))
                if s.module:
                    if len(actions) > left:
                        continue
                    value = self.demand(tile, {dst})
                    unit = 0.32 / len(actions)
                    score = unit * value["need"] if self.use else 0.085 * novelty
                    values.append(
                        dict(
                            pair=fam + "/" + tile,
                            direction=d,
                            score=score,
                            ceiling=unit,
                            legacy=0.085 * novelty,
                            **value,
                        )
                    )
                    if score > 0:
                        offer("reuse", actions, score, **details)
                elif s.frozen:
                    if sid not in s.sites | s.checks:
                        offer("check", actions, 2.0, **details)
                else:
                    n = len(s.order)
                    gap = min(8, len(self.seen[tile] - self.visits.keys()))
                    capacity, gain = gap, gap * u
                    if self.develop:
                        if tile not in forecasts:
                            targets = {
                                p
                                for p in self.seen[tile] - self.visits.keys()
                                if self.raw[p] == tile
                            }
                            forecasts[tile] = self.demand(tile, targets)
                        f = forecasts[tile]
                        capacity, gain = f["capacity"], f["gain"]
                        if any(
                            t.module
                            for (z, _), t in self.skills.trials.items()
                            if z == tile
                        ):
                            capacity = gain = 0.0
                    est = max(
                        practice_options(
                            len(programs),
                            n,
                            left,
                            capacity,
                            gain,
                            gap * err,
                            self.arm,
                            self.prior(tile, fam, n),
                        ),
                        key=lambda z: z["score"],
                        default=None,
                    )
                    if est and est["score"] > 0:
                        offer("practice", actions, **est, **details)
        if not options:
            decision = dict(kind="wait", actions=["noop"])
        else:
            high = max(x["score"] for x in options)
            decision = self.rng.choice([x for x in options if x["score"] == high])
        if values:
            decision["values"] = values
            decision["outside"] = max(
                (x["score"] for x in options if x["kind"] != "reuse"), default=0.0
            )
        return decision
