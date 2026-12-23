"""Shared randomized history followed by disjoint single-life policy evaluations."""

import os, json, random, time, platform, sys
from hashlib import sha256
from pathlib import Path
from copy import deepcopy
import numpy as np
from experiments.mars_growth_v21 import LIMIT, play
from src.algorithms.mars_growth_v21 import Memory
from src.algorithms.mars_timing_v22 import Timing, ARMS

ROOTS, TRAIN, LIVES = 16, 32, 48


def seeds(i, j):
    if not (0 <= i < ROOTS and 0 <= j < LIVES):
        raise ValueError((i, j))
    shift = 100 * i + j
    return 1900070000 + shift, 945001 + i, 830001 + shift, 850001 + shift


def episode(folder, i, j, a, m, samples):
    from src.environments.mars_blind_v20 import BlindMars
    from src.environments.mars_open_v17 import SOURCE

    assert a in (("trial",) if j < TRAIN else ARMS)
    ws, cs, ps, coin = seeds(i, j)
    random.seed(ws)
    np.random.seed(ws)
    world = BlindMars(folder, ws, cs, LIMIT)
    agent = Timing(m, j, ps, world.actions, a, samples, coin, LIMIT)
    trace = dict(
        version="v22",
        i=i,
        j=j,
        arm=a,
        seeds=list(seeds(i, j)),
        limit=LIMIT,
        device="cpu",
        python=platform.python_version(),
        numpy=np.__version__,
        config=sha256(SOURCE.read_bytes()).hexdigest(),
        map_sha=world._world.initial,
        actions=world.actions,
        initial=world.view(),
        begin=m.digest(),
        hypothesis=m.terminal_index,
        history=len(samples),
    )
    rows = play(world, agent)
    trace.update(
        records=rows,
        steps=world._world.steps,
        end=m.digest(),
        gates=agent.finish(trace["initial"], rows),
    )
    return trace, world


def run(root, i, replay):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    wall = time.monotonic()
    cpu = time.process_time()
    dest = root / ("replay" if replay else "run") / str(i)
    dest.mkdir()
    memory = Memory()
    samples = []
    key = None
    maps = set()
    for j in range(LIVES):
        if replay:
            deadline = time.monotonic() + 300
            while not (root / "run" / str(i) / f"{j}.ready").exists():
                if time.monotonic() > deadline:
                    raise TimeoutError((i, j))
                time.sleep(0.4)
        seen = set()
        for a in ("trial",) if j < TRAIN else ARMS:
            start = time.monotonic()
            m = memory if j < TRAIN else deepcopy(memory)
            folder = dest / f"{j}-{a}"
            trace, world = episode(folder, i, j, a, m, samples)
            raw = json.dumps(trace, allow_nan=False, separators=(",", ":")).encode()
            if j < TRAIN:
                samples.extend(trace["gates"])
            seen.add(trace["map_sha"])
            if replay:
                source = root / "run" / str(i) / folder.name
                assert (source / "trace.json").read_bytes() == raw
                assert (
                    sha256((source / "world.yaml").read_bytes()).hexdigest()
                    == trace["config"]
                )
                code = world._codec
                this = dict(
                    channels=code._channels, actions=code._actions, tiles=code._tiles
                )
                if key is None:
                    key = this
                assert this == key
            else:
                with (folder / "trace.json").open("xb") as f:
                    f.write(raw)
            print(
                "MATCH" if replay else "DONE",
                i,
                j,
                a,
                trace["steps"],
                sha256(raw).hexdigest(),
                time.monotonic() - start,
                flush=True,
            )
        assert len(seen) == 1 and seen.isdisjoint(maps)
        maps.update(seen)
        if not replay:
            (dest / f"{j}.ready").touch(exist_ok=False)
    if replay:
        with (dest / "key.json").open("x") as f:
            json.dump(key, f)
    print("COST", i, time.process_time() - cpu, time.monotonic() - wall, flush=True)


if __name__ == "__main__":
    assert sys.argv[2] in ("run", "replay")
    run(Path(sys.argv[1]), int(sys.argv[3]), sys.argv[2] == "replay")
