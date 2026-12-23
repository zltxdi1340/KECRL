"""Stable enumeration of Mars despawn candidates without editing Mars."""

from src.environments.mars_open_v17 import OpenMars


def coordinate(obj):
    return tuple(int(v) for v in obj.pos)


class StableOpenMars(OpenMars):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        balance = self.env._balance_chunk

        def stable_balance(chunk, objects):
            # Exactly one object can occupy a grid cell. Each class is sampled
            # once in this call; neither spawning nor removing affects other classes.
            ordered = sorted(objects, key=coordinate)
            assert len({coordinate(obj) for obj in ordered}) == len(ordered)
            return balance(chunk, ordered)

        self.env._balance_chunk = stable_balance
