"""Untrained interface check; no v19 trajectory or survival rule is used by the actor."""

from pathlib import Path
import json, sys, random, platform
import numpy as np
from src.environments.mars_blind_v20 import BlindMars


def choose(obs, actions, rng):
    return None if obs["busy"] else rng.choice(actions)


def run(root, i):
    ws, cs, ps = 1900050000 + i, 890000 + i, 780000 + i
    runs = []
    for label in ("first", "repeat"):
        out = root / f"{label}-{i}"
        random.seed(ws)
        np.random.seed(ws)
        world = BlindMars(out, ws, cs, 300)
        rng = random.Random(ps)
        obs = world.view()
        trace = dict(
            world_seed=ws,
            code_seed=cs,
            actor_seed=ps,
            budget=300,
            initial=obs,
            python=platform.python_version(),
            numpy=np.__version__,
            actions=world.actions,
            events=[],
        )
        while True:
            action = choose(obs, world.actions, rng)
            obs, done = world.step(action)
            trace["events"].append(dict(action=action, observation=obs))
            if done:
                break
        assert len(trace["events"]) == 300 or obs["terminal"]
        with (out / "blind.json").open("x") as file:
            json.dump(trace, file, allow_nan=False)
        runs.append(trace)
    assert runs[0] == runs[1]
    print(
        i,
        len(trace["events"]),
        sum(e["action"] is None for e in trace["events"]),
        len(world.actions),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
