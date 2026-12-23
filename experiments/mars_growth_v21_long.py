"""Continue original public v21 histories from life 13. No changes to the actor."""

from pathlib import Path
from hashlib import sha256
import json, os, platform, random, sys, time
import numpy as np

from experiments.mars_growth_v21 import (
    ARMS,
    ROOTS,
    LIVES as PREFIX,
    LIMIT,
    play,
    seeds as original_seeds,
)
from src.algorithms.mars_growth_v21 import Learner, Memory, more

LIVES = 100
VERSION = "v21-long"


def seeds(i, j):
    if not (0 <= i < ROOTS and 0 <= j < LIVES):
        raise ValueError((i, j))
    w, c, p = original_seeds(i, 0)
    return w + j, c, p + j


def restore(d, m):
    i, j, arm = d["i"], d["j"], d["arm"]
    assert tuple(d["seeds"]) == seeds(i, j) and d["limit"] == LIMIT
    assert d["version"] == ("v21" if j < PREFIX else VERSION)
    assert m.digest() == d["begin"] and m.terminal_index == d["hypothesis"]
    agent = Learner(m, j, d["seeds"][2], d["actions"], arm != "no_risk")
    obs = d["initial"]
    agent.start(obs)
    t = 0
    for row in d["records"]:
        events = row["events"]
        assert agent.choose(obs) == row["d"] and events
        for k, new in enumerate(events, 1):
            t += 1
            if not new["terminal"] and t < LIMIT:
                assert more(obs, row["d"], events[:k]) == (k < len(events))
            else:
                assert k == len(events)
        assert agent.learn(obs, row["d"], events) == row["result"]
        obs = events[-1]
    assert t == d["steps"] <= LIMIT and (obs["terminal"] or t == LIMIT)
    assert m.digest() == d["end"] and m.terminal_index == d["terminal_guess"]


def run(old, root, i):
    from src.environments.mars_blind_v20 import BlindMars
    from src.environments.mars_open_v17 import SOURCE

    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    dest = root / "run" / str(i)
    dest.mkdir()
    mem = {a: Memory() for a in ARMS}
    config = sha256(SOURCE.read_bytes()).hexdigest()
    maps = set()
    cpu0 = time.process_time()
    start = time.monotonic()
    for j in range(LIVES):
        ws, cs, ps = seeds(i, j)
        group = set()
        for arm in ARMS:
            if arm == "reset":
                mem[arm] = Memory()
            m = mem[arm]
            if j < PREFIX:
                d = json.loads(
                    (old / "run" / str(i) / f"{j}-{arm}" / "trace.json").read_text()
                )
                assert (d["i"], d["j"], d["arm"], d["config"]) == (i, j, arm, config)
                restore(d, m)
                group.add(d["map_sha"])
                continue
            wall = time.monotonic()
            random.seed(ws)
            np.random.seed(ws)
            folder = dest / f"{j}-{arm}"
            world = BlindMars(folder, ws, cs, LIMIT)
            group.add(world._world.initial)
            assert len(group) == 1
            agent = Learner(m, j, ps, world.actions, arm != "no_risk")
            d = dict(
                version=VERSION,
                i=i,
                j=j,
                arm=arm,
                seeds=[ws, cs, ps],
                python=platform.python_version(),
                numpy=np.__version__,
                device="cpu",
                limit=LIMIT,
                config=config,
                map_sha=world._world.initial,
                actions=world.actions,
                initial=world.view(),
                begin=m.digest(),
                hypothesis=m.terminal_index,
            )
            records = play(world, agent)
            d.update(
                records=records,
                steps=world._world.steps,
                end=m.digest(),
                terminal_guess=m.terminal_index,
                wall=time.monotonic() - wall,
            )
            with (folder / "trace.json").open("x") as f:
                json.dump(d, f, allow_nan=False)
        assert len(group) == 1 and group.isdisjoint(maps)
        maps.update(group)
        if j >= PREFIX:
            with (dest / f"{j}.ready").open("x") as f:
                f.write(str(j))
            print("DONE", i, j, flush=True)
    print("COST", i, time.process_time() - cpu0, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
