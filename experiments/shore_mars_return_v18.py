"""Post hoc shore withdrawal, reusing the pre-change multi trajectories."""

from pathlib import Path
import json, sys, time, random, os
import numpy as np
from experiments.mars_return_v18 import Life, seeds, LIMIT, ROOTS


def ready(agent, obs):
    return (
        agent.gate is not None
        and not obs["dead"]
        and obs["here"] != "water"
        and any(agent.explorer.walk.get(x, False) for x in obs["near"].values())
    )


def run(root, i, mode):
    from src.environments.mars_open_v17b import StableOpenMars

    assert (
        mode in ("shore", "recheck")
        and __debug__
        and os.environ["PYTHONHASHSEED"] == "0"
    )
    start = time.perf_counter()
    ws, seed = seeds(i)
    random.seed(ws)
    np.random.seed(ws)
    source = json.loads((root / "run" / str(i) / "multi" / "life.json").read_text())
    assert (
        source["world_seed"] == ws
        and source["agent_seed"] == seed
        and source["arm"] == "multi"
    )
    folder = root / mode / str(i)
    env = StableOpenMars(folder, ws, LIMIT, True)
    agent = Life(seed, "multi")
    obs = env.observation()
    assert obs == source["initial"] and env.initial == source["map_sha"]
    records = []
    switch = None
    while not env.done:
        t = env.steps
        if switch is None and ready(agent, obs):
            switch = t
            agent.disabled.add("water")
        d = agent.choose(obs, t)
        assert switch is None or not (
            d["kind"] == "reuse" and d["family"] == "propulsion"
        )
        before = obs
        events = []
        for action in d["actions"]:
            obs = env.act(action)
            events.append(dict(action=action, after=obs))
            if env.done:
                break
        outcome = agent.update(t, before, d, events)
        row = dict(t=t, decision=d, events=events, outcome=outcome)
        if switch is None:
            assert row == source["records"][len(records)]
        records.append(row)
    assert agent.gate == source["gate"] and (obs["dead"] or env.steps == LIMIT)
    if switch is None:
        assert records == source["records"]
    trace = dict(
        source,
        arm="shore",
        records=records,
        switch=switch,
        steps=env.steps,
        predictions=agent.evidence.predictions(),
    )
    trace.pop("wall_seconds")
    path = root / "shore" / str(i) / "life.json"
    if mode == "shore":
        with path.open("x") as f:
            json.dump(
                dict(trace, wall_seconds=time.perf_counter() - start),
                f,
                allow_nan=False,
            )
    else:
        old = json.loads(path.read_text())
        del old["wall_seconds"]
        assert old == trace
    print(mode, i, switch, env.steps, flush=True)


def analyze(root):
    from experiments.audit_mars_return_v18 import KEY, score, paired

    raw = json.loads((root / "run" / "summary.json").read_text())["rows"]
    pairs = []
    wait = 0
    for i in range(ROOTS):
        life = json.loads((root / "shore" / str(i) / "life.json").read_text())
        t = life["switch"]
        if t is None:
            continue
        samples = {tile: [] for tile in KEY}
        before = life["initial"]
        for r in life["records"]:
            d = r["decision"]
            after = r["events"][-1]["after"]
            if r["t"] >= t and d["kind"] == "wait":
                wait += 1
            if d["kind"] == "probe":
                tile = before["near"][before["facing"]]
                field, p = KEY[tile]
                old = before["inventory"][field]
                if old < 9:
                    y = int(after["inventory"][field] > old)
                    assert p == 0.5 or y == p
                    samples[tile].append((r["t"] + 1, y))
            before = after
        multi = score(raw["multi"][i]["samples"], t)
        shore = score(samples, t)
        assert multi["at_gate"] == shore["at_gate"]
        for tile, (field, _) in KEY.items():
            rows = samples[tile]
            assert life["predictions"].get(tile + "/" + field, 0.5) == (
                1 + sum(v for _, v in rows)
            ) / (2 + len(rows))
        pairs.append(dict(index=i, switch=t, multi=multi, shore=shore))
    a = [p["multi"] for p in pairs]
    b = [p["shore"] for p in pairs]
    comp = {k: paired(a, b, k) for k in ("after", "new", "first")}
    print(len(pairs), wait, comp)
    for rows in (a, b):
        print([np.mean([r[k] for r in rows]) for k in ("after", "new", "first")])
    with (root / "shore" / "summary.json").open("x") as f:
        json.dump(dict(pairs=pairs, comp=comp, wait=wait), f, indent=2)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if sys.argv[2] == "analyze":
        analyze(root)
    else:
        run(root, int(sys.argv[3]), sys.argv[2])
