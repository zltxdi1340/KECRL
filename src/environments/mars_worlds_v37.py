"""Native Mars with the same four-neighbour observation in each historical world."""

from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
import shutil

import mars
from mars import constants
from src.environments.mars_life_v19 import LifeMars
from src.environments.mars_open_v17 import SIZE, SOURCE
from src.environments.mars_open_v17b import coordinate
from src.environments.mars_transfer_v26 import skip_pixels

WORLDS = ("default", "world_npc_ach", "world_terr_ach", "world_terr_npc_ach")


def config(world):
    if world not in WORLDS:
        raise ValueError(world)
    return SOURCE.parents[1] / world / "world.yaml"


class NativeLife(LifeMars):
    """Mars reads global constants, so each worker runs one life at a time."""

    def __init__(self, world, folder, seed, limit):
        source = config(world)
        folder.mkdir()
        path = folder / "world.yaml"
        shutil.copyfile(source, path)
        assert source.read_bytes() == path.read_bytes()
        with patch.object(mars.Env, "_obs", skip_pixels):
            env = self.env = mars.Env(
                area=(SIZE, SIZE),
                view=(9, 9),
                size=(63, 63),
                length=limit,
                seed=seed,
                reward=False,
                args=SimpleNamespace(gen_world=False, load_world=folder),
            )
            assert all(
                getattr(constants, k) == v
                for k, v in constants.yaml.load(path.read_text()).items()
            )
            env.reset()
        env._obs = lambda: skip_pixels(env)
        self.start = env._player.pos.copy()
        self.info = env.info
        self.initial = sha256(self.info["semantic"].tobytes()).hexdigest()
        self.extended = self.done = False
        self.last = None
        self.steps = 0
        balance = env._balance_chunk

        def stable(chunk, objects):
            ordered = sorted(objects, key=coordinate)
            assert len({coordinate(obj) for obj in ordered}) == len(ordered)
            return balance(chunk, ordered)

        env._balance_chunk = stable
