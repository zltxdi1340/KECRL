"""Post-run only: rebuild worlds from seed, replay anonymous actions, extract the scoring key."""

import json, random, sys, os
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.mars_growth_v21 import ARMS, LIMIT, LIVES, seeds
from src.environments.mars_blind_v20 import BlindMars
from src.environments.mars_open_v17 import SOURCE


def plain(o):
    return {k: list(v) if isinstance(v, tuple) else v for k, v in o.items()}


def replay(root, i):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    dest = root / "replay" / str(i)
    dest.mkdir()
    key = None
    for j in range(LIVES):
        ws, cs, ps = seeds(i, j)
        for a in ARMS:
            folder = root / "run" / str(i) / f"{j}-{a}"
            data = json.loads((folder / "trace.json").read_text())
            assert (data["version"], data["arm"], data["i"], data["j"]) == (
                "v21",
                a,
                i,
                j,
            )
            assert (
                data["config"]
                == sha256(SOURCE.read_bytes()).hexdigest()
                == sha256((folder / "world.yaml").read_bytes()).hexdigest()
            )
            assert data["seeds"] == [ws, cs, ps] and data["limit"] == LIMIT
            random.seed(ws)
            np.random.seed(ws)
            world = BlindMars(dest / f"{j}-{a}", ws, cs, LIMIT)
            codec = world._codec
            this = dict(
                channels=codec._channels, tiles=codec._tiles, actions=codec._actions
            )
            if key is None:
                key = this
            assert key == this and list(world.actions) == data["actions"]
            assert world._world.initial == data["map_sha"]
            o = world.view()
            assert plain(o) == data["initial"]
            for row in data["records"]:
                for e in row["events"]:
                    o, done = world.step(None if o["busy"] else row["d"]["a"])
                    assert plain(o) == e, (i, j, a, world._world.steps)
            assert done and world._world.steps == data["steps"]
            print("MATCH", i, j, a, data["steps"], flush=True)
    with (dest / "key.json").open("x") as f:
        json.dump(key, f)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), int(sys.argv[2]))
