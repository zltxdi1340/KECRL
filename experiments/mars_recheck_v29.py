"""Independent, bounded development replay for the ordinary-move repair."""

import gzip, os, sys, time, tempfile, platform
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from experiments.mars_transfer_v26 import (
    seed_world,
    life_for,
    LIMIT,
    SOURCE,
    effective,
    encode,
    aligned,
    select,
    Transfer,
    export,
    digest,
    publish,
    load,
    ROOT as ARCHIVE,
)
from experiments.audit_mars_transfer_v26 import validate, KEY, PANELS
from experiments.mars_cognition_v27 import validate_inputs
from src.algorithms.mars_recheck_v29 import Recheck

ROOT = Path("results/mars-recheck-v29-20261224")
DOC = Path("docs") / ROOT.name
N = 12
BUDGET = 4200
ARMS = tuple(
    (a, m)
    for a in ("cold", "K", "S", "KS")
    for m in ("old", "risk", "full")
    if m != "risk" or "K" in a
)


def seeds(stage, i, j):
    assert 0 <= i < N and 0 <= j < 10000
    offset = ["smoke", "donor", "target", "panel"].index(stage) * 1000000 + i * 10000
    return 2080000000 + offset + j, 130000000 + offset, 140000000 + offset + j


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


def audit_moves(ds, initial, mode):
    """Rebuild paid outcomes from primitive requests. No simulator labels in policy."""
    totals = {}
    spent = set()
    known = {}
    result = Counter()
    for doc in ds:
        o = doc["initial"]
        for r in doc["records"]:
            d = r["d"]
            verification = d.get("purpose") == "verify"
            if verification:
                assert mode == "full" and d["kind"] == "walk" and len(r["events"]) == 1
                assert d["score"] > 0 and d["actions"] == ["move_" + d["direction"]]
                assert (doc["j"], tuple(d["dst"][1:]), d["tile"]) not in spent
                result["checks"] += 1
            for ev in r["events"]:
                after = ev["after"]
                req = ev["request"]
                if req.startswith("move_"):
                    dr = req[5:]
                    z = o["near"][dr]
                    if z not in ("edge", "occupied"):
                        from src.algorithms.mars_ab_v23 import shift

                        sid = doc["j"], shift(tuple(o["pos"]), dr), z
                        row = totals.setdefault(z, dict(attempts=0, deaths=0, loss=0.0))
                        if d["kind"] == "walk" and (row["attempts"] or z in initial):
                            if d["score"] == 0.30:
                                result["seen_as_new"] += 1
                            if mode != "old":
                                assert d["score"] != 0.30
                        if row["deaths"]:
                            result["repeat_any"] += 1
                            result["repeat_any_died"] += int(after["dead"])
                            if d["kind"] == "walk":
                                result["repeat_walk"] += 1
                                result["repeat_walk_died"] += int(after["dead"])
                        if initial.get(z, {}).get("deaths") and d["kind"] == "walk":
                            result["donor_risk_walk"] += 1
                        if z == "lava":
                            result["lava_moves"] += 1
                            result["lava_deaths"] += int(after["dead"])
                            if row["deaths"]:
                                result["lava_repeat"] += 1
                                result["lava_repeat_deaths"] += int(after["dead"])
                        failed = after["pos"] == o["pos"] and not after["dead"]
                        if verification:
                            assert z == d["tile"] and sid not in spent
                            result["check_blocked"] += int(failed)
                            result["check_dead"] += int(after["dead"])
                        if failed and d["kind"] == "walk":
                            result["blocked_walk"] += 1
                        if failed and known.get(z) is False:
                            result["repeat_blocked"] += 1
                        if not after["dead"]:
                            known[z] = after["pos"] != o["pos"]
                        spent.add(sid)
                        row["attempts"] += 1
                        row["deaths"] += int(after["dead"])
                        hp = o["inventory"]["health"]
                        row["loss"] += (
                            1.0
                            if after["dead"]
                            else max(0, hp - after["inventory"]["health"]) / max(1, hp)
                        )
                o = after
    return totals, dict(result)


def raw_online(stage, i, arm, mode, bank, exposure, budget):
    actor = (
        Transfer(seeds(stage, i, 0)[1], arm, None, bank)
        if mode == "old"
        else Recheck(seeds(stage, i, 0)[1], arm, bank, exposure, verify=mode == "full")
    )
    with tempfile.TemporaryDirectory(dir="tmp") as scratch:
        ds = list(execute(Path(scratch), stage, i, actor, budget))
    for j, doc in enumerate(ds):
        assert doc["seeds"] == list(seeds(stage, i, j))
    metrics, registered = validate(ds, bank, budget)
    motion, more = audit_moves(ds, exposure, mode)
    assert set(registered) == {
        x["family"] + "/" + x["tile"] for x in export(actor)["S"]
    }
    assert actor.steps == budget
    if mode != "old":
        for z in set(exposure) | set(motion):
            row = asdict(actor.exposures[z])
            for k in row:
                assert (
                    abs(
                        row[k]
                        - exposure.get(z, {}).get(k, 0)
                        - motion.get(z, {}).get(k, 0)
                    )
                    < 1e-7
                )
    metrics.update(more)
    metrics.update(
        {
            f"qualified_{f}": sum(key.startswith(f + "/") for key in registered)
            for f in ("propulsion", "contact")
        }
    )
    for f in ("propulsion", "contact"):
        metrics[f"success_{f}"] = sum(
            r["d"]["kind"] == "reuse"
            and r["d"]["family"] == f
            and r["result"]["success"]
            for doc in ds
            for r in doc["records"]
        )
    info = dict(
        metrics=metrics,
        bank=export(actor) if stage in ("donor", "smoke") else None,
        motion=motion if stage in ("donor", "smoke") else None,
        maps=[d["map_sha"] for d in ds],
    )
    return ds, info


def smoke():
    ds, meta = raw_online("smoke", 0, "cold", "old", {}, {}, 840)
    for i, mode in enumerate(("risk", "full"), 1):
        raw_online("smoke", i, "KS", mode, meta["bank"], meta["motion"], 840)


def path(stage, i, arm, mode):
    return ROOT / stage / f"{i}-{arm}-{mode}"


def get(p):
    m = load(p.with_suffix(".json"))
    assert digest(ROOT / "lock.json") == m["lock"]
    assert p == path(*m["identity"])
    raw = gzip.decompress(p.with_suffix(".gz").read_bytes())
    assert m["trace"] == sha256(raw).hexdigest()
    return m, raw


def job(args):
    stage, i, arm, mode, repeat = args
    p = path(stage, i, arm, mode)
    check_lock()
    start = time.monotonic()
    bank = {}
    exposure = {}
    parent = None
    if stage == "target":
        parent_path = path("donor", i, "cold", "old")
        parent = digest(parent_path.with_suffix(".json"))
        assert load(ROOT / "donor.json")["hashes"][str(parent_path)] == parent
        source, _ = get(parent_path)
        bank = select(source["bank"], arm, i)
        if "K" in arm:
            exposure = source["motion"]
    if stage == "panel":
        parent = digest(ROOT / "target.json")
        assert load(ROOT / "target.json")["lock"] == digest(ROOT / "lock.json")
        with tempfile.TemporaryDirectory(dir="tmp") as scratch:
            ds = list(cases(Path(scratch), stage, i))
        assert len(ds) == 80
        info = dict(maps=[d["map_sha"] for d in ds])
    else:
        ds, info = raw_online(stage, i, arm, mode, bank, exposure, BUDGET)
    raw = encode(ds)
    meta = dict(
        identity=[stage, i, arm, mode],
        parent=parent,
        lock=digest(ROOT / "lock.json"),
        start=sha256(encode([bank, exposure])).hexdigest(),
        trace=sha256(raw).hexdigest(),
        **info,
    )
    if not repeat:
        with p.with_suffix(".gz").open("xb") as f:
            f.write(gzip.compress(raw, compresslevel=2, mtime=0))
        publish(p.with_suffix(".json"), meta)
    else:
        assert get(p) == (meta, raw)
        publish(p.with_suffix(".repeat"), dict(meta=digest(p.with_suffix(".json"))))
    print(
        "repeat" if repeat else "run",
        stage,
        i,
        arm,
        mode,
        round(time.monotonic() - start, 3),
        flush=True,
    )


def freeze():
    import mars, numpy

    validate_inputs()
    files = {
        str(p): digest(p)
        for p in (
            DOC / "protocol.md",
            Path(__file__),
            Path("experiments/stats_mars_recheck_v29.py"),
            SOURCE,
            ARCHIVE / "receipt.json",
        )
    }
    for m in list(sys.modules.values()):
        if not getattr(m, "__file__", None):
            continue
        p = Path(m.__file__).resolve()
        if p.suffix == ".py" and (
            p.is_relative_to(Path.cwd() / "src")
            or p.is_relative_to(Path.cwd() / "experiments")
            or p.is_relative_to(Path(mars.__file__).parent)
        ):
            files[str(p)] = digest(p)
    ids = set()
    for stage in ("smoke", "donor", "target", "panel"):
        for i in range(N):
            for j in range(BUDGET):
                x = hash((seeds(stage, i, j)[0], 1)) % (2**31 - 1)
                assert x not in ids
                ids.add(x)
    publish(
        ROOT / "lock.json",
        dict(
            files=files,
            python=sys.version,
            exe=sys.executable,
            numpy=numpy.__version__,
            host=platform.node(),
            device="CPU",
            threads=1,
            arms=list(map(list, ARMS)),
            budget=BUDGET,
            roots=N,
            world_ids=len(ids),
        ),
    )


def check_lock():
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert all(
        digest(Path(k)) == v for k, v in load(ROOT / "lock.json")["files"].items()
    )


def run(stage):
    check_lock()
    previous = {"donor": None, "target": "donor", "panel": "target"}[stage]
    arms = {"donor": [("cold", "old")], "target": ARMS, "panel": [("panel", "held")]}[
        stage
    ]
    tasks = [(stage, i, a, m) for i in range(N) for a, m in arms]
    (ROOT / stage).mkdir(exist_ok=True)
    for repeat in (False, True):
        with ProcessPoolExecutor(max_workers=24) as pool:
            list(pool.map(job, [(*t, repeat) for t in tasks]))
    maps = (
        set(load(ROOT / (previous + ".json"))["maps"])
        if previous
        else set(load(ARCHIVE / "release.json")["maps"])
    )
    if not previous:
        for st, n in [("target", 48), ("craft", 24)]:
            for i in range(n):
                maps.update(load(ARCHIVE / st / f"score-{i}.json")["maps"])
        for f in (ARCHIVE.parent / "mars-icml-v25-20261224").glob("*/*.json"):
            if f.name in ("online.json", "panels.json"):
                maps.update(load(f)["maps"])
    before = len(maps)
    matched = {}
    hashes = {}
    for t in tasks:
        p = path(*t)
        m, _ = get(p)
        h = digest(p.with_suffix(".json"))
        assert load(p.with_suffix(".repeat")) == dict(meta=h)
        hashes[str(p)] = h
        for j, value in enumerate(m["maps"]):
            assert matched.setdefault((t[1], j), value) == value
    assert len(set(matched.values())) == len(matched) and maps.isdisjoint(
        matched.values()
    )
    maps.update(matched.values())
    check_lock()
    publish(
        ROOT / (stage + ".json"),
        dict(
            hashes=hashes,
            lock=digest(ROOT / "lock.json"),
            maps=sorted(maps),
            unique=len(maps) - before,
        ),
    )
    print("passed", stage, len(hashes), len(maps) - before, flush=True)


if __name__ == "__main__":
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    arg = sys.argv[1]
    if arg == "smoke":
        smoke()
    elif arg == "freeze":
        freeze()
    else:
        run(arg)
