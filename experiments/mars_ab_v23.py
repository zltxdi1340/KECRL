"""Versioned Mars development streams. Each worker owns one arm of one root."""

import os, time, json, random, sys, platform, gzip, tempfile
from pathlib import Path
from hashlib import sha256
import numpy as np
from src.algorithms.mars_ab_v23 import blind, Open, A_ARMS, B_ARMS, Timing
from experiments.mars_growth_v21 import Memory, play
from src.environments.mars_blind_v20 import BlindMars
from src.environments.mars_life_v19 import LifeMars, effective
from src.environments.mars_open_v17 import SOURCE
from src.environments.mars_ab_v23 import fixture, response

LIMIT = 420
GROUPS = {
    "smoke": (1, 4, 240, 1),
    "pilot": (4, 8, 1260, 1),
    "batch": (16, 100, 4200, 4),
}
PANELS = {
    "A": ("control", "food", "drink", "energy", "danger"),
    "B": (
        "tree",
        "water",
        "grass",
        "stone",
        "iron",
        "coal",
        "diamond",
        "sand",
        "path",
        "lava",
    ),
}


def tasks(stage):
    for i in range(GROUPS[stage][0]):
        for group in ("A", "B"):
            arms = A_ARMS if group == "A" else B_ARMS
            if stage == "pilot":
                arms = (
                    ("context", "original")
                    if group == "A"
                    else ("kecrl", "reuse", "eer", "eager", "bare")
                )
            for a in (*arms, "panel"):
                yield i, group, a


def seeds(stage, i, group, j):
    assert 0 <= i < GROUPS[stage][0] and 0 <= j < 10000
    offset = (
        list(GROUPS).index(stage) * 1000000
        + ("A", "B", "Ap", "Bp").index(group) * 200000
        + i * 10000
    )
    return (1910000000 + offset + j, 20000000 + offset, 30000000 + offset + j)


def seed_world(w):
    random.seed(w)
    np.random.seed(w)


def panel(folder, stage, i, group):
    from experiments.audit_mars_return_v18 import KEY

    for rep in range(GROUPS[stage][3]):
        for n, case in enumerate(PANELS[group]):
            for k, op in enumerate(
                ("noop", "sleep") if group == "A" else ("move", "do")
            ):
                j = rep * 100 + n * 2 + k
                ws, _, _ = seeds(stage, i, group + "p", rep if group == "A" else j)
                _, cs, _ = seeds(stage, i, group, 0)
                seed_world(ws)
                dest = folder / str(j)
                if group == "A":
                    d = fixture(dest, ws, cs, case, op)
                else:
                    d = response(dest, ws, case, KEY[case][0], op)
                yield dict(j=j, rep=rep, op=op, steps=len(d["events"]), **d)


def acquisition(folder, stage, i, arm):
    memory = Memory()
    samples = []
    for j in range(GROUPS[stage][1]):
        ws, cs, ps = seeds(stage, i, "A", j)
        seed_world(ws)
        world = BlindMars(folder / str(j), ws, cs, LIMIT)
        if arm in ("reset", "random"):
            memory = Memory()
        m = memory
        agent = blind(m, j, ps, world.actions, arm, samples, LIMIT)
        initial = world.view()
        begin = m.digest()
        prior = m.terminal_index
        rows = play(world, agent)
        gates = agent.finish(initial, rows) if isinstance(agent, Timing) else []
        samples.extend(gates)
        key = world._codec
        assert world._world.done
        yield dict(
            j=j,
            seeds=[ws, cs, ps],
            steps=world._world.steps,
            initial=initial,
            records=rows,
            begin=begin,
            end=m.digest(),
            map_sha=world._world.initial,
            prior=prior,
            hypothesis=m.terminal_index,
            gates=gates,
            channels=key._channels,
        )


def exploration(folder, stage, i, arm):
    _, cs, _ = seeds(stage, i, "B", 0)
    agent = Open(cs, arm)
    budget = GROUPS[stage][2]
    j = 0
    while agent.steps < budget:
        ws, cs, ps = seeds(stage, i, "B", j)
        seed_world(ws)
        life = LifeMars(folder / str(j), ws, min(LIMIT, budget - agent.steps), True)
        agent.reset(j)
        agent.rng.seed(ps)
        obs = life.observation()
        initial = obs
        records = []
        offset = agent.steps
        while not life.done:
            before = obs
            d = agent.choose(obs, min(LIMIT - life.steps, budget - agent.steps))
            events = []
            while len(events) < len(d["actions"]) or obs["sleeping"]:
                a = "noop" if obs["sleeping"] else d["actions"][len(events)]
                actual = effective(obs, a)
                obs = life.act(a)
                events.append(dict(request=a, action=actual, after=obs))
                if life.done:
                    break
            result = agent.update(before, d, events)
            records.append(dict(d=d, events=events, result=result))
        assert life.steps == agent.steps - offset and agent.steps <= budget
        yield dict(
            j=j,
            seeds=[ws, cs, ps],
            steps=life.steps,
            initial=initial,
            records=records,
            map_sha=life.initial,
            offset=offset,
            evidence=agent.evidence.history,
        )
        agent.evidence.history = []
        j += 1


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")).encode()


def job(root, stage, i, group, arm, mode):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert (i, group, arm) in set(tasks(stage))
    assert mode in ("run", "repeat")
    path = root / stage / f"{i}-{group}-{arm}"
    path.mkdir(parents=True, exist_ok=True)
    marker = path / (mode + ".json")
    assert not marker.exists()
    wall = time.time()
    cpu = time.process_time()
    dest = Path(tempfile.mkdtemp(prefix=mode + "-", dir=path))
    src = json.loads((path / "run.json").read_bytes()) if mode == "repeat" else None
    rows = []
    iterator = (
        panel(dest, stage, i, group)
        if arm == "panel"
        else (acquisition if group == "A" else exploration)(dest, stage, i, arm)
    )
    config = sha256(SOURCE.read_bytes()).hexdigest()
    for entry in iterator:
        f = str(entry["j"]) + "/trace.json.gz"
        entry.update(
            stage=stage, group=group, arm=arm, root=i, version="v23", config=config
        )
        raw = encode(entry)
        info = [f, sha256(raw).hexdigest(), entry["steps"]]
        assert (
            sha256((dest / f).with_name("world.yaml").read_bytes()).hexdigest()
            == config
        )
        if src:
            assert src["rows"][len(rows)] == info
            fn = path / src["directory"] / f
            assert gzip.decompress(fn.read_bytes()) == raw
            assert sha256(fn.with_name("world.yaml").read_bytes()).hexdigest() == config
        else:
            with (dest / f).open("xb") as out:
                out.write(gzip.compress(raw, compresslevel=1, mtime=0))
        rows.append(info)
    if src:
        assert rows == src["rows"]
    stats = dict(
        directory=dest.name,
        rows=rows,
        version="v23",
        config=config,
        start=wall,
        elapsed=time.time() - wall,
        cpu=time.process_time() - cpu,
        python=platform.python_version(),
        numpy=np.__version__,
        device="cpu",
    )
    tmp = dest / "receipt.json"
    tmp.write_bytes(encode(stats))
    os.link(tmp, marker)
    print(mode, stage, i, group, arm, len(rows), sum(t[2] for t in rows), flush=True)


if __name__ == "__main__":
    job(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), *sys.argv[4:])
