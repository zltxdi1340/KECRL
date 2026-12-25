"""Same local observation interface in two worlds. No added actions in Crafter."""

import contextlib
from hashlib import sha256
from unittest.mock import patch
import numpy as np
import mars
from src.environments.mars_life_v19 import LifeMars, DIRECTIONS, effective
from src.environments.mars_open_v17b import coordinate


class Craft:
    def __init__(self, ws, limit):
        import crafter

        e = self.env = crafter.Env(
            area=(48, 48),
            view=(9, 9),
            size=(63, 63),
            seed=ws,
            length=limit,
            reward=False,
        )
        balance = e._balance_chunk
        e._balance_chunk = lambda c, o: balance(c, sorted(o, key=coordinate))
        e.reset()
        self.start = e._player.pos.copy()
        self.initial = sha256(e._sem_view().tobytes()).hexdigest()
        self.steps = 0
        self.done = False

    def observation(self):
        p = self.env._player
        w = self.env._world
        near = {}
        objects = {}
        for d, delta in DIRECTIONS.items():
            pos = p.pos + delta
            if not all(0 <= x < 48 for x in pos):
                near[d] = "edge"
                continue
            z, obj = w[pos]
            near[d] = "occupied" if obj is not None else z
            if obj is not None:
                objects[d] = type(obj).__name__.lower()
        return dict(
            pos=(p.pos - self.start).tolist(),
            near=near,
            here=w[p.pos][0],
            facing=next(d for d, v in DIRECTIONS.items() if tuple(p.facing) == v),
            inventory={k: int(v) for k, v in p.inventory.items()},
            dead=bool(p.health <= 0),
            sleeping=bool(p.sleeping),
            objects=objects,
        )

    def act(self, a):
        assert not self.done
        effective(self.observation(), a)
        _, _, self.done, _ = self.env.step(self.env.action_names.index(a))
        self.steps += 1
        return self.observation()


def skip_pixels(env, size=None, save_terrain=False):
    # Terrain preview is always rendered at reset in daylight. Night noise
    # in the ordinary RGB renderer uses *simulation* RNG, even for blind agents.
    if save_terrain:
        assert env._world.daylight >= 0.5
        return np.zeros((1, 1, 3), dtype=np.uint8)
    if env._world.daylight < 0.5:
        shape = tuple(env._local_view._grid * (env._size // env._view))
        env._world.random.uniform(32, 127, shape)


def life_for(craft, folder, ws, limit, fast=True):
    if craft:
        l = Craft(ws, limit)
    else:
        with (
            patch.object(mars.Env, "_obs", skip_pixels)
            if fast
            else contextlib.nullcontext()
        ):
            l = LifeMars(folder, ws, limit, True)
    if fast:
        l.env._obs = lambda: skip_pixels(l.env)
    return l
