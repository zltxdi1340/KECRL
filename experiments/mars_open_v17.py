"""Bounded development lives. Only launch in the isolated Mars interpreter."""

import json, os, platform, random, sys, time
from pathlib import Path
import numpy as np

from src.algorithms.mars_open_v17 import ARMS, Explorer

LIMIT = 240
ROOTS = 24


def seeds(index):
    if not 0 <= index < ROOTS:
        raise ValueError(index)
    return 1900010000 + index, 720101 + index


def run(root, index):
    from src.environments.mars_open_v17 import OpenMars, SOURCE
    from hashlib import sha256

    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    world_seed, agent_seed = seeds(index)
    dest = root / str(index)
    dest.mkdir()
    maps = set()
    for arm in ARMS:
        start = time.perf_counter()
        random.seed(world_seed)
        np.random.seed(world_seed)
        env = OpenMars(dest / arm, world_seed, LIMIT, arm != "native")
        maps.add(env.initial)
        assert len(maps) == 1
        agent = Explorer(agent_seed, arm)
        obs = env.observation()
        trace = dict(
            index=index,
            world_seed=world_seed,
            agent_seed=agent_seed,
            arm=arm,
            limit=LIMIT,
            initial=obs,
            map_sha=env.initial,
            config_sha=sha256(SOURCE.read_bytes()).hexdigest(),
            python=platform.python_version(),
            numpy=np.__version__,
            device="cpu",
            records=[],
        )
        while not env.done:
            t = env.steps
            decision = agent.decide(obs, LIMIT - t)
            events = []
            for a in decision["actions"]:
                obs = env.act(a)
                events.append(dict(action=a, after=obs))
                if env.done:
                    break
            outcome = agent.update(decision, events)
            trace["records"].append(
                dict(t=t, decision=decision, events=events, outcome=outcome)
            )
        assert obs["dead"] or env.steps == LIMIT
        trace.update(steps=env.steps, wall_seconds=time.perf_counter() - start)
        with (dest / arm / "life.json").open("x") as file:
            json.dump(trace, file, allow_nan=False)
        print(index, arm, env.steps, obs["dead"], flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
