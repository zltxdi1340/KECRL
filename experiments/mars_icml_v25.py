"""Versioned paired Mars B collection. Online jobs have no panel data dependency."""

import gzip, os, sys, time, tempfile, json
from hashlib import sha256
from pathlib import Path
from experiments.mars_ab_v23 import (
    seed_world,
    LifeMars,
    LIMIT,
    SOURCE,
    effective,
    encode,
)
from experiments.audit_mars_ab_v23 import publish, load
from src.algorithms.mars_probe_v231 import aligned
from src.algorithms.mars_icml_v25 import ARMS, CORE, GRID, GRID_ARMS, Selector

GROUPS = {"smoke": (1, 420, 1), "cal": (6, 4200, 0), "batch": (80, 4200, 4)}
VERSION = "mars-icml-v25"
CONFIG = sha256(SOURCE.read_bytes()).hexdigest()


def arms(stage):
    return {
        "smoke": (*ARMS, "bare"),
        "cal": ("joint", "bare", *GRID_ARMS),
        "batch": ARMS,
    }[stage]


def binding(root, stage):
    if stage == "batch":
        spec = load(root / "freeze.json")
        assert spec["version"] == VERSION and spec["arms"] == list(ARMS)
        assert spec["groups"] == {k: list(v) for k, v in GROUPS.items()}
        assert (
            spec["rate"] in GRID
            and spec["rate"] == load(root / "cal" / "gate.json")["rate"]
        )
        return spec["rate"], sha256((root / "freeze.json").read_bytes()).hexdigest()
    return 11, sha256((root / "development.json").read_bytes()).hexdigest()


def seeds(stage, i, j, panel=False):
    assert 0 <= i < GROUPS[stage][0] and 0 <= j < 10000
    offset = 1000000 * list(GROUPS).index(stage) + i * 10000
    return (
        1960000000 + 10000000 * panel + offset + j,
        60000000 + offset,
        70000000 + offset + j,
    )


def cases(folder, stage, i):
    from experiments.mars_ab_v23 import PANELS
    from experiments.audit_mars_return_v18 import KEY
    from src.environments.mars_ab_v23 import response

    for rep in range(GROUPS[stage][2]):
        for n, tile in enumerate(PANELS["B"]):
            for k, op in enumerate(("move", "do")):
                j = 100 * rep + 2 * n + k
                ws = seeds(stage, i, j, True)[0]
                seed_world(ws)
                d = response(folder / str(j), ws, tile, KEY[tile][0], op)
                yield dict(j=j, rep=rep, steps=1, **d)


def execute(folder, stage, i, arm, rate):
    agent = Selector(seeds(stage, i, 0)[1], arm, rate)
    budget = GROUPS[stage][1]
    j = 0
    while agent.steps < budget:
        ws, cs, ps = seeds(stage, i, j)
        seed_world(ws)
        life = LifeMars(folder / str(j), ws, min(LIMIT, budget - agent.steps), True)
        agent.reset(j)
        agent.rng.seed(ps)
        obs = initial = life.observation()
        records = []
        offset = agent.steps
        while not life.done:
            before = obs
            d = agent.choose(obs, min(LIMIT - life.steps, budget - agent.steps))
            events = []
            while len(events) < len(d["actions"]) or obs["sleeping"]:
                a = "noop" if obs["sleeping"] else d["actions"][len(events)]
                if d["kind"] == "probe" and a == "do" and not aligned(j, obs, d):
                    assert events
                    d["aborted"] = True
                    break
                actual = effective(obs, a)
                obs = life.act(a)
                events.append(dict(request=a, action=actual, after=obs))
                if life.done:
                    break
            result = agent.update(before, d, events)
            records.append(dict(d=d, menu=agent.menu, events=events, result=result))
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


def job(root, stage, i, arm, mode):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert arm in (*arms(stage), "panel") and mode in ("run", "repeat")
    rate, bound = binding(root, stage)
    assert 0 <= i < GROUPS[stage][0]
    if arm == "panel":
        assert (
            GROUPS[stage][2] and load(root / stage / "online.json")["binding"] == bound
        )
    base = root / stage / f"{i}-{arm}"
    base.mkdir(parents=True, exist_ok=True)
    marker = base / (mode + ".json")
    if marker.exists():
        cached = load(marker)
        assert cached["binding"] == bound and cached["identity"] == [
            stage,
            i,
            arm,
            mode,
        ]
        return
    start = time.time()
    cpu = time.process_time()
    folder = Path(tempfile.mkdtemp(dir=base, prefix=mode + "-"))
    config = sha256(SOURCE.read_bytes()).hexdigest()
    rows = []
    old = load(base / "run.json") if mode == "repeat" else None
    stream = (
        cases(folder, stage, i)
        if arm == "panel"
        else execute(folder, stage, i, arm, rate)
    )
    if old:
        assert old["binding"] == bound and old["identity"] == [stage, i, arm, "run"]
    for x in stream:
        x.update(
            version=VERSION, binding=bound, root=i, arm=arm, stage=stage, config=config
        )
        raw = encode(x)
        f = str(x["j"]) + "/trace.json.gz"
        assert (
            sha256((folder / f).with_name("world.yaml").read_bytes()).hexdigest()
            == config
        )
        if old:
            data = base / old["directory"] / f
            assert gzip.decompress(data.read_bytes()) == raw
            assert (
                sha256(data.with_name("world.yaml").read_bytes()).hexdigest() == config
            )
        else:
            with (folder / f).open("xb") as w:
                w.write(gzip.compress(raw, compresslevel=1, mtime=0))
        rows.append([f, sha256(raw).hexdigest(), x["steps"]])
    assert not old or old["rows"] == rows
    publish(
        marker,
        dict(
            rows=rows,
            binding=bound,
            identity=[stage, i, arm, mode],
            directory=folder.name,
            start=start,
            end=time.time(),
            cpu=time.process_time() - cpu,
        ),
    )
    print(mode, i, arm, len(rows), flush=True)


def traces(root, stage, i, arm):
    _, bound = binding(root, stage)
    base = root / stage / f"{i}-{arm}"
    a, b = (load(base / f"{m}.json") for m in ("run", "repeat"))
    assert a["directory"] != b["directory"] and a["rows"] == b["rows"] and a["rows"]
    for m, row in zip(("run", "repeat"), (a, b)):
        assert row["identity"] == [stage, i, arm, m] and row["binding"] == bound
        assert Path(row["directory"]).name == row["directory"] and row[
            "directory"
        ].startswith(m + "-")
    for n, (f, digest, steps) in enumerate(a["rows"]):
        j = n if arm != "panel" else 100 * (n // 20) + n % 20
        assert f == f"{j}/trace.json.gz"
        for row in (a, b):
            assert (
                sha256(
                    (base / row["directory"] / str(j) / "world.yaml").read_bytes()
                ).hexdigest()
                == CONFIG
            )
        raw = gzip.decompress((base / a["directory"] / f).read_bytes())
        assert sha256(raw).hexdigest() == digest
        x = json.loads(raw)
        assert [
            x[k]
            for k in (
                "version",
                "binding",
                "config",
                "stage",
                "root",
                "arm",
                "j",
                "steps",
            )
        ] == [VERSION, bound, CONFIG, stage, i, arm, j, steps]
        if arm == "panel":
            assert x["seed"] == seeds(stage, i, j, True)[0]
        else:
            assert x["seeds"] == list(seeds(stage, i, j))
        yield x


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    root, stage, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if mode == "queue":
        for arm in arms(stage):
            for i in range(GROUPS[stage][0]):
                print(i, arm)
    else:
        job(root, stage, int(sys.argv[4]), sys.argv[5], mode)
