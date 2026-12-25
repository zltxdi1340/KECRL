"""Online collection, donor export and sealed evaluation in independent processes."""

import gzip, os, sys, time, tempfile, json
from pathlib import Path
from hashlib import sha256
from experiments.mars_ab_v23 import seed_world, LIMIT, SOURCE, effective, encode
from experiments.audit_mars_ab_v23 import load, publish
from src.algorithms.mars_probe_v231 import aligned
from src.algorithms.mars_transfer_v26 import Transfer, export, select
from src.environments.mars_transfer_v26 import life_for

ROOT = Path("results/mars-transfer-v26-20261224")
GRID = (2, 5, 8, 11, 15, 20)
CAL = ("cold", *(f"r{x}" for x in GRID))
MARS = (
    "cold",
    "K",
    "S",
    "KS",
    "P",
    "KP",
    "no_use",
    "rate",
    "period",
    "dyn24",
    "first24",
    "r2",
    "r20",
)
CRAFT = ("cold", "reuse", "brier", "count_joint", "rate")
STAGES = {
    "smoke": 1,
    "csmoke": 1,
    "cal": 10,
    "donor": 48,
    "target": 48,
    "craft": 24,
    "panel": 48,
    "cpanel": 24,
}
ARMS = dict(
    smoke=("cold",),
    csmoke=("cold",),
    cal=CAL,
    donor=("cold",),
    target=MARS,
    craft=CRAFT,
    panel=("panel",),
    cpanel=("panel",),
)


def seeds(stage, i, j):
    assert i in range(STAGES[stage]) and j in range(10000)
    n = 1000000 * list(STAGES).index(stage) + i * 10000
    return 2010000000 + n + j, 100000000 + n, 110000000 + n + j


def execute(folder, stage, i, agent, budget=4200, fast=True):
    craft = stage in ("craft", "csmoke")
    j = 0
    while agent.steps < budget:
        ws, cs, ps = seeds(stage, i, j)
        seed_world(ws)
        life = life_for(
            craft, folder / str(j), ws, min(LIMIT, budget - agent.steps), fast
        )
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


def smoke(stage, fast):
    a = Transfer(seeds(stage, 0, 0)[1], "cold", 8, {}, stage == "csmoke")
    with tempfile.TemporaryDirectory(dir="tmp") as dest:
        rows = list(execute(Path(dest), stage, 0, a, 840, fast))
    b = export(a)
    Transfer(5, "KS", 8, b, stage == "csmoke")
    print(stage, fast, len(b["S"]), a.paid, flush=True)
    return sha256(encode([rows, b])).hexdigest()


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def base(stage, i, arm):
    return ROOT / stage / f"{i}-{arm}"


def artifacts(stage, i, arm):
    p = base(stage, i, arm)
    meta = load(p.with_suffix(".json"))
    assert (meta["stage"], meta["i"], meta["arm"]) == (stage, i, arm)
    raw = gzip.decompress(p.with_suffix(".gz").read_bytes())
    assert sha256(raw).hexdigest() == meta["sha"]
    return json.loads(raw)


def collect(stage, i, arm, task):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert (
        i in range(STAGES[stage]) and arm in ARMS[stage] and task in ("run", "repeat")
    )
    p = base(stage, i, arm)
    p.parent.mkdir(exist_ok=True)
    lock = ROOT / ("development.json" if stage == "cal" else "freeze.json")
    spec = load(lock)
    assert all(digest(Path(k)) == v for k, v in spec["files"].items())
    bank = {}
    parent = None
    if stage == "target":
        gate = load(ROOT / "donor-gate.json")
        path = base("donor", i, "cold").with_suffix(".json")
        parent = digest(path)
        assert gate["donors"][i] == parent
        bank = select(load(path)["bank"], arm, i)
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir="tmp") as dest:
        if arm == "panel":
            from experiments.audit_mars_transfer_v26 import cases

            assert load(ROOT / "release.json")["lock"] == digest(lock)
            rows = list(cases(Path(dest), stage, i))
            info = {}
        else:
            a = Transfer(
                seeds(stage, i, 0)[1], arm, spec.get("rate"), bank, stage == "craft"
            )
            rows = list(execute(Path(dest), stage, i, a))
            assert a.steps == 4200
            info = dict(
                bank=export(a) if stage == "donor" else None,
                paid=a.paid,
                initial=sha256(encode(bank)).hexdigest(),
                parent=parent,
            )
    raw = encode(rows)
    data = dict(
        stage=stage,
        i=i,
        arm=arm,
        lock=digest(lock),
        sha=sha256(raw).hexdigest(),
        **info,
    )
    if task == "run":
        with p.with_suffix(".gz").open("xb") as out:
            out.write(gzip.compress(raw, compresslevel=2, mtime=0))
        publish(p.with_suffix(".json"), data)
    else:
        assert data == load(p.with_suffix(".json")) and raw == gzip.decompress(
            p.with_suffix(".gz").read_bytes()
        )
        publish(p.with_suffix(".repeat"), dict(sha=digest(p.with_suffix(".json"))))
    print(task, stage, i, arm, round(time.monotonic() - start, 3), flush=True)


def calibrate():
    costs = {a: 0 for a in CAL}
    for i in range(STAGES["cal"]):
        for a in CAL:
            p = base("cal", i, a)
            m = load(p.with_suffix(".json"))
            assert load(p.with_suffix(".repeat"))["sha"] == digest(
                p.with_suffix(".json")
            )
            assert m["lock"] == digest(ROOT / "development.json")
            cost = sum(
                len(r["events"])
                for d in artifacts("cal", i, a)
                for r in d["records"]
                if r["d"]["kind"] == "reuse"
            )
            assert cost == m["paid"]
            costs[a] += cost
    rate = min(GRID, key=lambda x: abs(costs["cold"] - costs["r" + str(x)]))
    publish(ROOT / "calibration.json", dict(costs=costs, rate=rate))


if __name__ == "__main__":
    if sys.argv[1] == "calibrate":
        calibrate()
    elif sys.argv[1] == "jobs":
        for stage in sys.argv[2:]:
            for i in range(STAGES[stage]):
                for a in ARMS[stage]:
                    print(stage, i, a)
    else:
        task, stage, i, a = sys.argv[1:]
        collect(stage, int(i), a, task)
