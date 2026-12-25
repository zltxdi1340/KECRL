"""Development and probing over the v29 menu. No access to evaluation targets."""

from src.algorithms.mars_recheck_v29 import Recheck, VALUE
from src.algorithms.mars_ab_v23 import DELTAS, shift
from src.knowledge.mars_return_v18 import CHANNELS


def observable_support(evidence, tile, inventory):
    """Remaining prior mass on measurable channels, discounted for censoring."""
    keys = [("do", tile, k) for k in CHANNELS]
    valid = [k for k in keys if inventory[k[-1]] < 9]
    if not valid:
        return 0.0
    observable = (1 + sum(evidence.hits[k] for k in valid)) / (
        1 + sum(evidence.hits[k] for k in keys)
    )
    return observable * sum(2 / (2 + evidence.count[k]) for k in valid) / len(valid)


def exclusive(raw, walk, targets):
    """Discard coordinates observable from another locally known walkable cell."""
    adjacent = {shift(p, d) for p in targets for d in DELTAS}
    return {
        p
        for p in adjacent
        if not any(walk.get(raw.get(shift(p, d))) is True for d in DELTAS)
    }


class Marginal(Recheck):
    def __init__(self, seed, probe=True, practice=True, base=False):
        super().__init__(seed, "cold", {}, {})
        self.change_probe = probe
        self.change_practice = practice
        if base:
            self.rule = "count_base"

    def forecasts(self, tiles):
        forecasts = super().forecasts(tiles)
        if self.change_practice:
            for z, f in forecasts.items():
                cells = exclusive(self.raw, self.walk, f["sites"])
                hidden = len(cells - self.raw.keys()) / 3
                known = max(
                    (
                        self.residual(self.raw[p], p)
                        for p in cells & self.raw.keys() - self.visits.keys()
                        if self.raw[p] not in ("occupied", "edge")
                    ),
                    default=0.0,
                )
                f.update(
                    gain=min(8.0, known + hidden * f["frontier"]),
                    capacity=min(8.0, hidden),
                )
        return forecasts

    def rank(self, hard, left):
        o = self._observation
        for x in hard:
            kind = x["kind"]
            if kind != "probe" and kind != "practice":
                continue
            z = x["tile"]
            dst = tuple(x["dst"])
            orient = x["direction"] != o["facing"]
            if self.change_probe:
                value = observable_support(self.evidence, z, o["inventory"])
            else:
                value = self.evidence.uncertainty("do", z)[0]
            turn = 0.0
            if orient and ("move", dst, z) not in self.evidence.seen:
                turn = 2 / (2 + self.evidence.count["move", z, "reach"])
            if kind == "probe" and self.change_probe:
                x.update(
                    score=VALUE * (value + turn) / len(x["actions"]),
                    observable=value,
                    turn=turn,
                )
            if kind == "practice" and self.change_practice:
                # Count only actions before any possible change of the initial tile.
                observe = (
                    x["program"][0] == "do" and ("do", dst, z) not in self.evidence.seen
                )
                embedded = VALUE * (turn + (value if observe else 0.0))
                x.update(score=x["score"] + embedded, embedded=embedded)
        return super().rank(hard, left)
