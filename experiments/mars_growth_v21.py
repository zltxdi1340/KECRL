"""Paired blind lives. Action selection receives only an obfuscated stream."""

from pathlib import Path
import random, sys, json, os, time, platform
from hashlib import sha256
import numpy as np
from src.algorithms.mars_growth_v21 import Learner, Memory, more

ARMS = ("continual", "reset", "no_risk")
ROOTS = 16
LIVES = 12
LIMIT = 420


def seeds(i, j):
    if not -4 <= i < ROOTS or not 0 <= j < LIVES:
        raise ValueError((i, j))
    return 1900060000 + 100 * i + j, 935001 + i, 810001 + 100 * i + j


def play(world, agent):
    obs = world.view()
    agent.start(obs)
    rows = []
    done = False
    while not done:
        start = obs
        d = agent.choose(obs)
        events = []
        while True:
            obs, done = world.step(None if obs["busy"] else d["a"])
            events.append(obs)
            if done or not more(start, d, events):
                break
        result = agent.learn(start, d, events)
        rows.append(dict(d=d, events=events, result=result))
    return rows


def run(root, i, count=LIVES):
    from src.environments.mars_blind_v20 import BlindMars
    from src.environments.mars_open_v17 import SOURCE

    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    dest = root / str(i)
    dest.mkdir()
    memories = {a: Memory() for a in ARMS}
    maps = set()
    for j in range(count):
        ws, cs, ps = seeds(i, j)
        group = set()
        for arm in ARMS:
            wall = time.perf_counter()
            if arm == "reset":
                memories[arm] = Memory()
            m = memories[arm]
            random.seed(ws)
            np.random.seed(ws)
            folder = dest / f"{j}-{arm}"
            world = BlindMars(folder, ws, cs, LIMIT)
            group.add(world._world.initial)
            assert len(group) == 1
            agent = Learner(m, j, ps, world.actions, arm != "no_risk")
            trace = dict(
                version="v21",
                i=i,
                j=j,
                arm=arm,
                seeds=[ws, cs, ps],
                python=platform.python_version(),
                numpy=np.__version__,
                device="cpu",
                limit=LIMIT,
                config=sha256(SOURCE.read_bytes()).hexdigest(),
                map_sha=world._world.initial,
                actions=world.actions,
                initial=world.view(),
                begin=m.digest(),
                hypothesis=m.terminal_index,
            )
            records = play(world, agent)
            trace.update(
                records=records,
                steps=world._world.steps,
                end=m.digest(),
                terminal_guess=m.terminal_index,
                wall=time.perf_counter() - wall,
            )
            with (folder / "trace.json").open("x") as f:
                json.dump(trace, f, allow_nan=False)
            print(
                i,
                j,
                arm,
                trace["steps"],
                m.terminal_index,
                len(m.fx.history),
                len(m.fx.library.modules),
                flush=True,
            )
        assert group.isdisjoint(maps)
        maps.update(group)


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        int(sys.argv[2]),
        int(sys.argv[3]) if len(sys.argv) > 3 else LIVES,
    )
