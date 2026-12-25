"""v23.1: restrict turn-and-interact proposals to empirically blocked neighbors."""

from src.algorithms.mars_ab_v23 import Open, site, shift


def aligned(j, obs, d):
    direction = obs["facing"]
    actual = site(j, shift(tuple(obs["pos"]), direction))
    return (
        direction == d["direction"]
        and list(actual) == d["dst"]
        and obs["near"][direction] == d["tile"]
    )


class BoundOpen(Open):
    def choose(self, o, left):
        seen = self.evidence.seen
        mask = set()
        for d, tile in o["near"].items():
            if d != o["facing"] and self.walk.get(tile, True):
                mask.add(("do", site(self.j, shift(tuple(o["pos"]), d)), tile))
        # Only filter proposals. No synthetic observations go into the ledger.
        mask -= seen
        seen.update(mask)
        try:
            return super().choose(o, left)
        finally:
            seen.difference_update(mask)
