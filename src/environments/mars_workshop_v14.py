"""Fixed-world fixtures and public observations for two distinct intervention families."""

from dataclasses import replace
import numpy as np
from src.environments.mars_schema_v10 import (
    MovementLab,
    INPUTS,
    ITEMS,
    MATERIALS,
    layout,
)

SCOPE = "world_terr_npc_ach/workshop-v14/1"
STOCK = {**dict.fromkeys(ITEMS, 1), "wood": 2, "iron": 4}
PLACE = ("place_table", "place_stone", "place_furnace")


class Workshop(MovementLab):
    def __init__(self, env, install, step, textures):
        super().__init__(env, install, step, textures)
        self.tiles = ("grass", *MATERIALS, "stone")
        self.rgb = np.asarray(
            [textures.get(t, (7, 7))[:, :, :3] for t in self.tiles], np.float32
        )
        assert set(PLACE) <= set(env.action_names)

    def visible(self):
        cells = {}
        for dx in range(-1, 2):
            for dy in range(-1, 2):
                if not (dx or dy):
                    continue
                i, j = 7 * (4 + dy), 7 * (4 + dx)
                patch = self.frame[i : i + 7, j : j + 7].transpose(1, 0, 2)
                errors = ((patch - self.rgb) ** 2).mean(axis=(1, 2, 3))
                if np.sum(errors == errors.min()) != 1:
                    raise ValueError("ambiguous RGB tile")
                cells[dx, dy] = self.tiles[int(errors.argmin())]
        return cells

    def read(self):
        near = set(self.visible().values())
        return {p: p.detect(self.inventory, near) for p in INPUTS}

    def reset(self, seed, missing=()):
        if set(missing) - set(STOCK) - set(MATERIALS):
            raise ValueError("unknown fixture")
        # Nine templates, all with clear front cell. No pose edits after reset.
        orientation = (0, 2, 3)[seed % 3]
        source = layout(4 * ((seed // 3) % 3) + orientation)
        tiles = {p: v for p, v in source.items() if v not in missing}
        self.install(self.env, seed, tiles)
        self.env._player.inventory.update(
            {t: 0 if t in missing else n for t, n in STOCK.items()}
        )
        self.seed = seed
        self.frame = self.env._obs()
        self.inventory = self.env._player.inventory.copy()
        self.log = []
        cells = self.visible()
        assert cells[0, 1] == "grass" and all(
            v == tiles.get(k, "grass") for k, v in cells.items()
        )
        seen = self.read()
        assert seen == {p: p.subject not in missing for p in INPUTS}
        return seen

    def craft(self, action, removed=None):
        return replace(
            super().craft(action, removed), environment_scope={"scope": SCOPE}
        )
