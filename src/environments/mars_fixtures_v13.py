"""Controlled history and label fixtures. No access from deployable policies."""

from dataclasses import asdict
from src.environments.mars_schema_v10 import INPUTS, ITEMS, MovementLab, layout


class FixtureLab(MovementLab):
    def response(self, seed, action, missing):
        if set(missing) - {c.subject for c in INPUTS}:
            raise ValueError("unknown omission")
        tiles = {p: v for p, v in layout(seed).items() if v not in missing}
        self.install(self.env, seed, tiles)
        self.env._player.inventory.update({v: int(v not in missing) for v in ITEMS})
        self.seed = seed
        self.frame = self.env._obs()
        self.inventory = self.env._player.inventory.copy()
        self.log = []
        if self.read() != {c: c.subject not in missing for c in INPUTS}:
            raise ValueError("fixture mismatch")
        return dict(seed=seed, row=asdict(self.craft(action)), log=self.log)
