"""Passive measurement of local, bare-hand resource transitions. No answer key."""

from collections import defaultdict
from src.algorithms.mars_open_v17 import DELTAS

CHANNELS = ("wood", "drink", "sapling", "stone", "coal", "iron", "diamond")
MAX_SITES = 4


def facing(obs):
    d = obs["facing"]
    dx, dy = DELTAS[d]
    x, y = obs["pos"]
    return obs["near"][d], (x + dx, y + dy)


class LocalEvidence:
    def __init__(self):
        self.sites = defaultdict(set)
        self.samples = defaultdict(list)

    def proposal(self, obs):
        tile, site = facing(obs)
        if (
            tile in ("edge", "occupied")
            or site in self.sites[tile]
            or len(self.sites[tile]) >= MAX_SITES
        ):
            return None
        return dict(kind="probe", tile=tile, dst=list(site), actions=["do"])

    def record(self, t, before, after):
        tile, site = facing(before)
        if self.proposal(before) is None or before["pos"] != after["pos"]:
            raise ValueError("invalid local probe")
        self.sites[tile].add(site)
        inv = before["inventory"]
        if any(v for k, v in inv.items() if k.endswith("_pickaxe")):
            raise ValueError("tool-assisted intervention")
        for name in CHANNELS:
            if inv[name] < 9:
                self.samples[tile, name].append(
                    (t, int(after["inventory"][name] > inv[name]))
                )

    def predictions(self):
        return {
            tile + "/" + name: (1 + sum(y for _, y in rows)) / (2 + len(rows))
            for (tile, name), rows in self.samples.items()
        }
