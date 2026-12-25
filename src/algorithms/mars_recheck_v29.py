"""Evidence-aware ranking of ordinary moves and one-step verification."""

from dataclasses import dataclass
from math import isfinite
from src.algorithms.mars_transfer_v26 import Transfer
from src.algorithms.mars_ab_v23 import shift, site

# Same scales as the joint selector's probe and per-step practice cost.
VALUE = 0.32
STEP = 0.045


@dataclass
class Exposure:
    """Actual exposure costs. Repeated visits cost time/health even at a spent site."""

    attempts: int = 0
    deaths: int = 0
    loss: float = 0.0

    def __post_init__(self):
        if not (
            type(self.attempts) is int
            and type(self.deaths) is int
            and 0 <= self.deaths <= self.attempts
            and isfinite(self.loss)
            and self.deaths <= self.loss <= self.attempts
        ):
            raise ValueError("invalid exposure summary")

    def observe(self, before, after):
        self.attempts += 1
        self.deaths += int(after["dead"])
        hp = before["inventory"]["health"]
        self.loss += (
            1.0
            if after["dead"]
            else max(0.0, (hp - after["inventory"]["health"]) / max(1, hp))
        )

    @property
    def risk(self):
        return self.loss / self.attempts if self.attempts else 0.0


def record_moves(ledger, before, events):
    o = before
    for event in events:
        req = event["request"]
        after = event["after"]
        if req.startswith("move_"):
            z = o["near"][req[5:]]
            if z not in ("occupied", "edge"):
                ledger.setdefault(z, Exposure()).observe(o, after)
        o = after


class Recheck(Transfer):
    """Retain v26 menus and eligibility, amend only ordinary movement ranking."""

    def __init__(self, seed, arm, bank, exposures, verify=True):
        if arm not in ("cold", "K", "S", "KS") or set(bank) != set(
            arm if arm != "cold" else ""
        ):
            raise ValueError("wrong recipient")
        super().__init__(seed, arm, None, bank)
        self.allow_verify = verify
        self.exposures = {z: Exposure(**v) for z, v in exposures.items()}
        counts = {
            z: n
            for (op, z, f), n in self.evidence.count.items()
            if (op, f) == ("move", "reach")
        }
        if set(counts) != set(self.exposures) or not self.walk.keys() <= counts.keys():
            raise ValueError("unbound movement data")
        for z, n in counts.items():
            row = self.exposures[z]
            if (
                row.attempts < n
                or row.attempts - row.deaths < self.evidence.hits["move", z, "reach"]
                or (z in self.walk) != (row.deaths < row.attempts)
            ):
                raise ValueError("inconsistent movement history")

    def choose(self, o, left):
        self._observation = o
        try:
            return super().choose(o, left)
        finally:
            self._observation = None

    def rank(self, hard, left):
        # The legacy generator can still offer 0.30 after a fatal transition.
        # Never give that unseen bonus to a material with movement evidence.
        for x in hard:
            if x["kind"] != "walk":
                continue
            z = x["tile"]
            key = "move", z, "reach"
            n = self.evidence.count[key]
            if n:
                risk = self.exposures[z].risk
                q = self.evidence.hits[key] / n
                novelty = 1 / (1 + self.visits[tuple(x["dst"][1:])])
                x.update(score=0.07 * novelty * q - VALUE * risk, reach=q, risk=risk)
        if self.allow_verify and left >= 1:
            o = self._observation
            for d, z in o["near"].items():
                if self.walk.get(z) is not False:
                    continue
                sid = site(self.j, shift(tuple(o["pos"]), d))
                if ("move", sid, z) in self.evidence.seen:
                    continue
                risk = self.exposures[z].risk
                gain = self.evidence.uncertainty("move", z)[1]
                score = VALUE * (gain - risk) - STEP
                if score <= 0:
                    continue
                # Keep the original action type for primitive cost and event audits.
                # A better offer that already starts with this move wins normally.
                hard.append(
                    dict(
                        kind="walk",
                        purpose="verify",
                        tile=z,
                        direction=d,
                        actions=["move_" + d],
                        dst=list(sid),
                        score=score,
                        risk=risk,
                        gain=gain,
                    )
                )
        return super().rank(hard, left)

    def update(self, before, d, events):
        result = super().update(before, d, events)
        record_moves(self.exposures, before, events)
        return result
