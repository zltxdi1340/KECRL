"""Two primitive actions on the existing native Mars workbench, with paid resets."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments import mars_preflight_v1 as fixture
from src.environments.mars_transfer_v26 import skip_pixels

MINERALS = ("stone", "coal", "iron", "diamond")
TOOLS = (None, "wood_pickaxe", "stone_pickaxe", "iron_pickaxe")
MOVES = ("move_up", "move_right", "move_down", "move_left")
DIRECTIONS = ((0, -1), (1, 0), (0, 1), (-1, 0))
WORLDS = fixture.WORLDS


class Workbench:
    """Process-local Mars configuration. Scenes contain one patch at radius two."""

    def __init__(self, world, seed, fast=True):
        assert world in WORLDS
        self.world = world
        self.temp = TemporaryDirectory(dir="tmp")
        self.e = fixture.build(world, Path(self.temp.name), seed)
        if fast:
            self.e._obs = lambda: skip_pixels(self.e)
        self.rows = []

    def close(self):
        self.temp.cleanup()

    def run(self, key, item, tool, direction, choice):
        assert (
            item in MINERALS
            and 0 <= tool < 4
            and 0 <= direction < 4
            and 0 <= choice < 4
        )
        env = self.e
        dx, dy = DIRECTIONS[direction]
        _, initial = fixture.install(env, key, {(2 * dx, 2 * dy): item}, TOOLS[tool])
        assert not any(initial[m] for m in MINERALS)
        assert all(initial[t] == int(t == TOOLS[tool]) for t in TOOLS[1:])
        assert env._world[(12 + 2 * dx, 12 + 2 * dy)] == (item, None)
        _, before = fixture.step(env, MOVES[choice])
        player = env._player
        cx, cy = DIRECTIONS[choice]
        assert tuple(player.pos) == (12 + cx, 12 + cy) and tuple(player.facing) == (
            cx,
            cy,
        )
        target, obj = env._world[tuple(player.pos + player.facing)]
        assert obj is None and target == (item if choice == direction else "grass")
        _, after = fixture.step(env, "do")
        assert tuple(player.pos) == (12 + cx, 12 + cy) and tuple(player.facing) == (
            cx,
            cy,
        )
        assert env._step == 2 and not player.sleeping and player.health > 0
        assert all(before[k] == after[k] == initial[k] for k in TOOLS[1:])
        assert before[item] == 0 and after[item] in (0, 1)
        assert target == item or after[item] == 0
        # A miss contributes to the skill loss, never to the ore response bank.
        event = dict(
            seed=key,
            goal=item,
            tool=tool,
            ray=direction,
            move=choice,
            face=target,
            before=before,
            after=after,
        )
        self.rows.append(event)
        return event

    def ledger(self, start):
        rows = self.rows[start:]
        assert rows
        return {
            "steps": 2 * len(rows),
            "digest": hashlib.sha256(
                json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
        }
