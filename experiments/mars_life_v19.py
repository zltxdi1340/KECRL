"""Run or independently replay a CPU development life in the isolated Mars interpreter."""

from hashlib import sha256
from pathlib import Path
import json, os, platform, random, sys, time
import numpy as np
from src.algorithms.mars_life_v19 import ARMS, Controller, LIMIT

ROOTS = 24


def seeds(i):
    if not -8 <= i < ROOTS:
        raise ValueError(i)
    return 1900040000 + i, 760001 + i


def run(root, i, mode):
    from src.environments.mars_life_v19 import LifeMars, effective
    from src.environments.mars_open_v17 import SOURCE

    assert (
        __debug__ and os.environ["PYTHONHASHSEED"] == "0" and mode in ("run", "replay")
    )
    ws, seed = seeds(i)
    dest = root / mode / str(i)
    dest.mkdir()
    maps = set()
    for arm in ARMS:
        start = time.perf_counter()
        random.seed(ws)
        np.random.seed(ws)
        env = LifeMars(dest / arm, ws, LIMIT, True)
        maps.add(env.initial)
        assert len(maps) == 1
        obs = env.observation()
        path = root / "run" / str(i) / arm / "life.json"
        if mode == "replay":
            trace = json.loads(path.read_text())
            assert obs == trace["initial"] and env.initial == trace["map_sha"]
            for r in trace["records"]:
                for e in r["events"]:
                    assert effective(obs, e["request"]) == e["action"]
                    obs = env.act(e["request"])
                    assert obs == e["after"], (i, arm, env.steps)
            assert env.done and env.steps == trace["steps"]
            print("MATCH", i, arm, env.steps, flush=True)
            continue
        agent = Controller(seed, arm)
        trace = dict(
            version="v19",
            index=i,
            arm=arm,
            world_seed=ws,
            agent_seed=seed,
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
            before = obs
            d = agent.decide(obs, t)
            events = []
            while len(events) < len(d["actions"]) or obs["sleeping"]:
                req = "noop" if obs["sleeping"] else d["actions"][len(events)]
                actual = effective(obs, req)
                obs = env.act(req)
                events.append(dict(request=req, action=actual, after=obs))
                if env.done:
                    break
            outcome = agent.update(t, before, d, events)
            trace["records"].append(
                dict(t=t, decision=d, events=events, outcome=outcome)
            )
        assert obs["dead"] or env.steps == LIMIT
        trace.update(
            steps=env.steps,
            predictions=agent.evidence.predictions(),
            wall=time.perf_counter() - start,
        )
        with path.open("x") as f:
            json.dump(trace, f, allow_nan=False)
        print(
            i,
            arm,
            env.steps,
            obs["dead"],
            list(agent.supply.libraries["local_supply"].modules),
            flush=True,
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[3]), sys.argv[2])
