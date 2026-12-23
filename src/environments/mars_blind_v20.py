"""Candidate v20 agent boundary. The codebook belongs to the environment only."""

import random

DIRECTIONS = ("right", "down", "left", "up")


def permuted(labels, rng):
    names = sorted(labels)
    if not names or len(set(names)) != len(names):
        raise ValueError("missing or duplicate label")
    rng.shuffle(names)
    return tuple(names)


class Codebook:
    def __init__(self, seed, channels, tiles, actions):
        rng = random.Random(seed)
        self._channels = permuted(channels, rng)
        self._tiles = {name: i for i, name in enumerate(permuted(tiles, rng))}
        self._actions = permuted(actions, rng)
        self.actions = tuple(range(len(self._actions)))

    def encode(self, obs):
        if set(obs["inventory"]) != set(self._channels):
            raise ValueError("unexpected channel set")
        if set(obs["near"]) != set(DIRECTIONS) or set(obs["objects"]) != {
            d for d in DIRECTIONS if obs["near"][d] == "occupied"
        }:
            raise ValueError("inconsistent neighborhood")
        return dict(
            pos=tuple(obs["pos"]),
            facing=DIRECTIONS.index(obs["facing"]),
            here=self._tiles[obs["here"]],
            adjacent=tuple(
                self._tiles[obs["objects"].get(d, obs["near"][d])] for d in DIRECTIONS
            ),
            values=tuple(obs["inventory"][k] for k in self._channels),
            busy=bool(obs["sleeping"]),
            terminal=bool(obs["dead"]),
        )

    def decode(self, action, obs):
        if obs["dead"]:
            raise ValueError("terminated")
        if obs["sleeping"]:
            if action is not None:
                raise ValueError("forced transition")
            return "noop"
        if type(action) is not int or action not in self.actions:
            raise ValueError("invalid primitive")
        return self._actions[action]


class BlindMars:
    """One step per request or forced tick. No reward, oracle, menu hints or event text."""

    def __init__(self, out, world_seed, code_seed, limit):
        from src.environments.mars_life_v19 import LifeMars
        from src.environments.mars_open_v17 import STROKES
        from mars import constants

        self._world = LifeMars(out, world_seed, limit, True)
        self._obs = self._world.observation()
        ids = self._world.env._sem_view._obj_ids
        names = [k if isinstance(k, str) else k.__name__.lower() for k in ids]
        self._codec = Codebook(
            code_seed,
            self._obs["inventory"],
            [*constants.materials, "edge", *names],
            [*self._world.env.action_names, *STROKES],
        )
        self.actions = self._codec.actions

    def view(self):
        return self._codec.encode(self._obs)

    def step(self, action):
        if self._world.done:
            raise ValueError("episode over")
        request = self._codec.decode(action, self._obs)
        self._obs = self._world.act(request)
        return self.view(), self._world.done
