"""Four-neighbour object labels; no source of distant information."""

from src.environments.mars_open_v17 import DIRECTIONS
from src.environments.mars_open_v17b import StableOpenMars


def effective(obs, request):
    if obs["sleeping"]:
        if request != "noop":
            raise ValueError("only a paid noop may be submitted during sleep")
        if obs["inventory"]["energy"] < 9:
            return "sleep"
    return request


class LifeMars(StableOpenMars):
    def observation(self):
        obs = super().observation()
        obs["sleeping"] = bool(self.env._player.sleeping)
        ids = self.env._sem_view._obj_ids
        names = {
            v: k if isinstance(k, str) else k.__name__.lower() for k, v in ids.items()
        }
        x, y = map(int, self.info["player_pos"])
        obs["objects"] = {
            d: names[int(self.info["semantic"][x + dx, y + dy])]
            for d, (dx, dy) in DIRECTIONS.items()
            if obs["near"][d] == "occupied"
        }
        return obs

    def act(self, action):
        effective(self.observation(), action)
        return super().act(action)
