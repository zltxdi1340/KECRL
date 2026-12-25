"""New independent practice x deployment follow-up. No writes to the v29 archive."""

import ast
import datetime
import gzip
import inspect
import json
import os
import platform
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean

from experiments import icml_final_v29 as original
from experiments.icml_final_v29 import (
    LIMIT,
    KEY,
    PANELS,
    aligned,
    seed_world,
    life_for,
    effective,
    load,
    encode,
    digest,
    publish,
    validate,
    export,
    audit_moves,
)
from experiments.stats_mars_transfer_v26 import score
from experiments.stats_mars_icml_v25 import holm, contrast

ID = "icml-v29-factorial-20261224"
OUT = Path("results") / ID
ARMS = ("00", "10", "01", "11")
N = 48
WORKERS = 24
PREV = "3f6cd6334b0d77df0ba40634d1cc8c47247d7d3768b719e8af8c42781a130067"


def seeds(stage, i, j):
    assert 0 <= i < N and 0 <= j < 4200
    b = ("pilot", "online", "panel").index(stage) * 1000000 + i * 10000
    return 2120000000 + b + j, 170000000 + b, 180000000 + b + j


def agent(stage, i, arm):
    assert arm in ARMS
    a = original.controller(
        seeds(stage, i, 0)[1], "cold", "fixed" if arm == "00" else "full", {}, {}
    )
    if arm in ("01", "10"):
        a.develop, a.use = (k == "1" for k in arm)
    assert (a.develop, a.use, a.allow_verify) == (arm[0] == "1", arm[1] == "1", True)
    return a


# Same source as the locked executor, with this module's independent seeds.
def execute(folder, stage, i, agent, budget=4200, fast=True):
    craft = False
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


def cases(folder, stage, i):
    for rep in range(4):
        for n, tile in enumerate(PANELS["B"]):
            for k, op in enumerate(("move", "do")):
                j = 100 * rep + 2 * n + k
                ws = seeds(stage, i, j)[0]
                seed_world(ws)
                life = life_for(False, folder / str(j), ws, 1)
                player = life.env._player
                world = life.env._world
                pos = player.pos + player.facing
                _, obj = world[pos]
                if obj is not None:
                    world.remove(obj)
                world[pos] = tile
                player.inventory["drink"] = 6
                if stage == "panel":
                    life.info.update(
                        inventory=player.inventory.copy(), semantic=life.env._sem_view()
                    )
                o = life.observation()
                assert o["near"][o["facing"]] == tile
                z = life.act("do" if op == "do" else "move_" + o["facing"])
                field = KEY[tile][0] if op == "do" else "reach"
                y = (
                    z["inventory"][field] > o["inventory"][field]
                    if op == "do"
                    else z["pos"] != o["pos"] and not z["dead"]
                )
                yield dict(
                    j=j,
                    seed=ws,
                    kind=op,
                    tile=tile,
                    field=field,
                    y=int(y),
                    before=o,
                    after=z,
                    map_sha=life.initial,
                )


def bindings():
    original.check_lock()
    assert digest(original.ROOT / "receipt.json") == PREV
    for f in (execute, cases):
        assert ast.dump(ast.parse(inspect.getsource(f))) == ast.dump(
            ast.parse(inspect.getsource(getattr(original, f.__name__)))
        )
    files = [
        Path(__file__),
        Path("docs") / ID / "protocol.md",
        Path("tests/test_icml_v29_factorial.py"),
        original.ROOT / "lock.json",
        original.ROOT / "panel.json",
        original.ROOT / "receipt.json",
        Path("experiments/stats_mars_transfer_v26.py"),
        Path("experiments/stats_mars_icml_v25.py"),
    ]
    return {str(p): digest(p) for p in files}


def confirm():
    rec = load(OUT / "lock.json")
    assert rec["files"] == bindings() and rec["pilot"] == digest(OUT / "pilot.json")
    assert rec["exe"] == sys.executable and rec["python"] == sys.version
    return digest(OUT / "lock.json")


def validate_online(ds, i, stage, budget):
    assert all(d["seeds"] == list(seeds(stage, i, j)) for j, d in enumerate(ds))
    m, registered = validate(ds, {}, budget)
    _, more = audit_moves(ds, {}, "full")
    m.update(more)
    return m, registered


def collect(stage, i, arm):
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        if stage == "panel":
            return list(cases(Path(tmp), stage, i))
        a = agent(stage, i, arm)
        budget = 840 if stage == "pilot" else 4200
        ds = list(execute(Path(tmp), stage, i, a, budget))
        _, reg = validate_online(ds, i, stage, budget)
        assert set(reg) == {v["family"] + "/" + v["tile"] for v in export(a)["S"]}
        return ds


def pilot(arm):
    ds = collect("pilot", 0, arm)
    return dict(
        arm=arm, maps=[d["map_sha"] for d in ds], sha=sha256(encode(ds)).hexdigest()
    )


def setup():
    files = bindings()
    with ProcessPoolExecutor(4) as pool:
        pre = list(pool.map(pilot, ARMS))
    publish(OUT / "pilot.json", dict(rows=pre))
    assert files == bindings()
    if not (OUT / "lock.json").exists():
        publish(
            OUT / "lock.json",
            dict(
                files=files,
                exe=sys.executable,
                python=sys.version,
                host=platform.node(),
                device="CPU",
                workers=WORKERS,
                roots=N,
                pilot=digest(OUT / "pilot.json"),
                time=datetime.datetime.now().astimezone().isoformat(),
            ),
        )
    print("locked", confirm(), flush=True)


def file(stage, i, arm):
    return OUT / stage / f"{i}-{arm}.gz"


def job(task):
    stage, i, arm, repeat = task
    lock = confirm()
    p = file(stage, i, arm)
    if stage == "panel":
        assert load(OUT / "online.json")["lock"] == lock
    raw = encode(collect(stage, i, arm))
    if not repeat and not p.exists():
        with tempfile.NamedTemporaryFile(dir=p.parent) as f:
            f.write(gzip.compress(raw, mtime=0, compresslevel=2))
            f.flush()
            os.link(f.name, p)
    assert gzip.decompress(p.read_bytes()) == raw
    tag = "replay" if repeat else "run"
    publish(
        p.with_suffix("." + tag),
        dict(lock=lock, sha=digest(p), trace=sha256(raw).hexdigest()),
    )
    print(tag, stage, i, arm, flush=True)


def read(stage, i, arm):
    p = file(stage, i, arm)
    raw = gzip.decompress(p.read_bytes())
    assert (
        load(p.with_suffix(".run"))
        == load(p.with_suffix(".replay"))
        == dict(
            lock=digest(OUT / "lock.json"), sha=digest(p), trace=sha256(raw).hexdigest()
        )
    )
    return json.loads(raw)


def panel_checks(ds, i):
    assert len(ds) == 80
    for k, d in enumerate(ds):
        j = 100 * (k // 20) + k % 20
        z = PANELS["B"][(k % 20) // 2]
        f = KEY[z][0] if k % 2 else "reach"
        o, a = d["before"], d["after"]
        assert d["j"] == j and d["seed"] == seeds("panel", i, j)[0]
        assert o["near"][o["facing"]] == d["tile"] == z and d["field"] == f
        assert d["kind"] == ("do" if k % 2 else "move")
        assert d["y"] == int(
            a["inventory"][f] > o["inventory"][f]
            if k % 2
            else a["pos"] != o["pos"] and not a["dead"]
        )


def audit(task):
    stage, i, arm = task
    ds = read(stage, i, arm)
    if stage == "panel":
        panel_checks(ds, i)
    else:
        validate_online(ds, i, stage, 4200)
    return [d["map_sha"] for d in ds]


def stage_gate(stage):
    lock = confirm()
    online = stage == "online"
    tasks = [(stage, i, m) for i in range(N) for m in (ARMS if online else ("held",))]
    excluded = set(load(original.ROOT / "panel.json")["maps"])
    for row in load(OUT / "pilot.json")["rows"]:
        excluded.update(row["maps"])
    if not online:
        excluded.update(load(OUT / "online.json")["maps"])
    all_maps = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for (_, i, m), maps in zip(tasks, pool.map(audit, tasks)):
            for j, h in enumerate(maps):
                assert all_maps.setdefault((i, j), h) == h
    unique = set(all_maps.values())
    assert len(unique) == len(all_maps) and unique.isdisjoint(excluded)
    assert lock == confirm()
    gate = dict(
        lock=lock,
        maps=sorted(unique),
        files={str(file(*t)): digest(file(*t)) for t in tasks},
    )
    publish(OUT / (stage + ".json"), gate)
    print("gate", stage, len(tasks), len(unique), flush=True)


def effects(vals):
    a, b, c, d = [vals[k] for k in ARMS]
    return dict(
        practice=((a - b) + (c - d)) / 2,
        use=((a - c) + (b - d)) / 2,
        joint=a - d,
        interaction=(b - d) - (a - c),
        use_old=a - c,
        use_new=b - d,
        practice_old=a - b,
        practice_new=c - d,
    )


def analyze_one(i):
    panel = read("panel", i, "held")
    panel_checks(panel, i)
    row = {}
    for m in ARMS:
        ds = read("online", i, m)
        metrics, _ = validate_online(ds, i, "online", 4200)
        events = [x for d in ds for x in d["evidence"]]
        out = score(events, panel, [])
        row[m] = {**out, **metrics}
    return row


def summarize(rows):
    assert len(rows) == N
    diff = [effects({m: r[m]["auc"] for m in ARMS}) for r in rows]
    tests = {
        k: contrast([v[k] for v in diff], k in ("practice", "use", "joint"))
        for k in diff[0]
    }
    for k, p in holm({k: d["p"] for k, d in tests.items() if "p" in d}).items():
        d = tests[k]
        d.update(holm=p, passed=bool(p < 0.05 and d["lo"] > 0 and d["mean"] >= 0.005))
    keys = (
        "auc",
        "end",
        "practice",
        "check",
        "development",
        "reuse",
        "probe",
        "calls",
        "success",
        "deaths",
        "visited",
        "new",
    )
    return dict(
        tests=tests,
        means={m: {k: mean(r[m][k] for r in rows) for k in keys} for m in ARMS},
    )


def run():
    if not (OUT / "lock.json").exists():
        setup()
    for stage, arms in (("online", ARMS), ("panel", ("held",))):
        confirm()
        (OUT / stage).mkdir(exist_ok=True)
        if not (OUT / (stage + ".json")).exists():
            for repeat in (False, True):
                with ProcessPoolExecutor(WORKERS) as pool:
                    list(
                        pool.map(
                            job, [(stage, i, m, repeat) for i in range(N) for m in arms]
                        )
                    )
        stage_gate(stage)
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(analyze_one, range(N)))
    publish(OUT / "rows.json", dict(rows=rows))
    publish(OUT / "summary.json", summarize(rows))
    confirm()
    publish(
        OUT / "receipt.json",
        dict(
            steps=N * (4200 * 4 + 80),
            files={
                str(p.relative_to(OUT)): digest(p)
                for p in sorted(OUT.rglob("*"))
                if p.is_file() and p.name != "receipt.json"
            },
        ),
    )
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
