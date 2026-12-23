"""Fresh-process physical replay and anonymous decision-chain verification."""

import json, os, random, sys, time
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.mars_growth_v21_long import (
    seeds,
    restore,
    ARMS,
    PREFIX,
    LIVES,
    LIMIT,
    Memory,
)
from experiments.replay_mars_growth_v21 import plain


def replay(old, root, i):
    from src.environments.mars_blind_v20 import BlindMars
    from src.environments.mars_open_v17 import SOURCE

    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    dest = root / "replay" / str(i)
    dest.mkdir()
    key = json.loads((old / "replay" / str(i) / "key.json").read_text())
    mem = {a: Memory() for a in ARMS}
    cpu0 = time.process_time()
    wall = time.monotonic()
    config = sha256(SOURCE.read_bytes()).hexdigest()
    for j in range(LIVES):
        ws, cs, _ = seeds(i, j)
        base = (old if j < PREFIX else root) / "run" / str(i)
        if j >= PREFIX:
            deadline = time.monotonic() + 240
            while not (base / f"{j}.ready").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError((i, j))
                time.sleep(0.5)
        for a in ARMS:
            folder = base / f"{j}-{a}"
            raw = (folder / "trace.json").read_bytes()
            d = json.loads(raw)
            assert (d["i"], d["j"], d["arm"], d["config"]) == (i, j, a, config)
            assert sha256((folder / "world.yaml").read_bytes()).hexdigest() == config
            if a == "reset":
                mem[a] = Memory()
            restore(d, mem[a])
            if j < PREFIX:
                continue
            random.seed(ws)
            np.random.seed(ws)
            env = BlindMars(dest / f"{j}-{a}", ws, cs, LIMIT)
            codec = env._codec
            assert key == dict(
                tiles=codec._tiles,
                actions=list(codec._actions),
                channels=list(codec._channels),
            )
            assert (
                list(env.actions) == d["actions"] and env._world.initial == d["map_sha"]
            )
            obs = env.view()
            assert plain(obs) == d["initial"]
            for row in d["records"]:
                for e in row["events"]:
                    obs, done = env.step(None if obs["busy"] else row["d"]["a"])
                    assert plain(obs) == e, (i, j, a, env._world.steps)
            assert done and env._world.steps == d["steps"]
            print("MATCH", i, j, a, d["steps"], sha256(raw).hexdigest(), flush=True)
    print("COST", i, time.process_time() - cpu0, time.monotonic() - wall, flush=True)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
