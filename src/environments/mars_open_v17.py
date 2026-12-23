"""One native generated world per life. The policy gets only four adjacent cells."""

from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import shutil
import numpy as np
import mars
from mars import constants

DIRECTIONS = {"right": (1, 0), "down": (0, 1), "left": (-1, 0), "up": (0, -1)}
STROKES = ("paddle_a", "paddle_b")
WORLD = "default"
SOURCE = Path(mars.__file__).resolve().parents[1] / "final_world" / WORLD / "world.yaml"
SIZE = 48


def propulsion(first, second):
    return first in STROKES and second in STROKES and first != second


class OpenMars:
    """The optional extension adds two primitive strokes, never a swim command."""

    def __init__(self, out, seed, limit, extended):
        out.mkdir()
        cfg = out / "world.yaml"
        shutil.copyfile(SOURCE, cfg)
        assert cfg.read_bytes() == SOURCE.read_bytes()
        self.env = mars.Env(
            area=(SIZE, SIZE),
            view=(9, 9),
            size=(63, 63),
            length=limit,
            seed=seed,
            reward=False,
            args=SimpleNamespace(gen_world=False, load_world=out),
        )
        assert "water" not in constants.walkable
        self.extended = extended
        self.last = None
        self.env.reset()
        self.start = self.env._player.pos.copy()
        self.initial = sha256(self.env.info["semantic"].tobytes()).hexdigest()
        self.done = False
        self.steps = 0
        self.info = self.env.info

    def observation(self):
        # Global semantic buffer stays inside the environment boundary.
        info = self.info
        pos = info["player_pos"]
        grid = info["semantic"]
        around = {}
        for d, (dx, dy) in DIRECTIONS.items():
            x, y = int(pos[0]) + dx, int(pos[1]) + dy
            if not (0 <= x < SIZE and 0 <= y < SIZE):
                around[d] = "edge"
            else:
                code = int(grid[x, y])
                around[d] = (
                    constants.materials[code - 1]
                    if 1 <= code <= len(constants.materials)
                    else "occupied"
                )
        return dict(
            pos=(pos - self.start).tolist(),
            near=around,
            here=info["walk_in"],
            facing=next(
                d for d, v in DIRECTIONS.items() if tuple(info["player_facing"]) == v
            ),
            inventory={k: int(v) for k, v in info["inventory"].items()},
            dead=bool(info["dead"]),
        )

    def act(self, action):
        if self.done:
            raise RuntimeError("episode ended")
        env = self.env
        prev = env._player.pos.copy()
        if action in STROKES:
            if not self.extended:
                raise ValueError("no added actions in native world")
            if self.last is None:
                self.last = action
            else:
                dst = prev + np.asarray(env._player.facing)
                material, obj = env._world[dst]
                if (
                    propulsion(self.last, action)
                    and material == "water"
                    and obj is None
                ):
                    # Isolated extension: one adjacent move via the Mars collision grid.
                    env._world.move(env._player, dst)
                self.last = None
            primitive = "noop"
        else:
            self.last = None
            primitive = action
        _, reward, done, info = env.step(env.action_names.index(primitive))
        self.steps += 1
        self.info = info
        self.done = bool(done)
        assert reward == 0 and env._episode == 1 and env._step == self.steps
        assert np.abs(env._player.pos - prev).sum() <= 1
        return self.observation()
