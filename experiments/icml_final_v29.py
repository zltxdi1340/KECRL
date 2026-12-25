"""Frozen v29 evaluation. New seeds and new storage for all arms."""

import gzip, os, sys, time, tempfile, platform, datetime, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from experiments.mars_recheck_v29 import (
    ROOT as DEV,
    audit_moves,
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
    validate,
    KEY,
    PANELS,
    validate_inputs,
    Recheck,
)
from src.algorithms.mars_icml_v25 import Selector

ROOT = Path("results/kecrl-icml-final-v29-20261224")
DOC = Path("docs") / ROOT.name
ALGORITHM = "5768350c759394f8c25ed6f54aeb9ff147100113dcada3e6d4c7b79a1cbc5171"
N = 64
BUDGET = 4200
COMP = (
    "reuse",
    "count_base",
    "count_joint",
    "eer",
    "information",
    "ees",
    "budget",
    "progress",
)
ABLATE = ("brier", "no_use", "no_gain", "no_cost", "fixed")
ARMS = (
    ("cold", "full"),
    *(("cold", m) for m in COMP + ABLATE),
    ("S", "full"),
    *((a, m) for a in ("K", "KS") for m in ("full", "risk", "legacy")),
)
WORKERS = 26


def seeds(stage, i, j):
    assert 0 <= i < N and 0 <= j < 10000
    offset = ("smoke", "pilot", "donor", "target", "panel").index(
        stage
    ) * 1000000 + i * 10000
    return 2110000000 + offset + j, 150000000 + offset, 160000000 + offset + j


def verify_algorithm():
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert digest(ROOT / "algorithm.json") == ALGORITHM
    body = load(ROOT / "algorithm.json")
    assert digest(ROOT / "algorithm.tar.gz") == body["archive"]
    assert all(digest(Path(f)) == h for f, h in body["files"].items())


class LegacyMenu(Recheck):
    """Ablate v29 ordinary-move reranking while retaining the same input bank."""

    def rank(self, hard, left):
        return Transfer.rank(self, hard, left)


def controller(seed, a, m, bank, exposure):
    assert (a, m) in ARMS
    if m == "legacy":
        return LegacyMenu(seed, a, bank, exposure, verify=False)
    policy = Recheck(seed, a, bank, exposure, verify=m != "risk")
    if m in COMP + ABLATE:
        # Match only the three historical selector switches. All comparison
        # arms keep Recheck.rank and the same movement and qualification code.
        settings = Selector(seed, m)
        assert not settings.mask and settings.arm == policy.arm
        policy.rule, policy.develop, policy.use = (
            settings.rule,
            settings.develop,
            settings.use,
        )
    return policy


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


def raw_online(stage, i, arm, mode, bank, exposure, budget):
    actor = controller(seeds(stage, i, 0)[1], arm, mode, bank, exposure)
    movement = {"legacy": "old", "risk": "risk"}.get(mode, "full")
    with tempfile.TemporaryDirectory(dir="tmp") as scratch:
        ds = list(execute(Path(scratch), stage, i, actor, budget))
    for j, doc in enumerate(ds):
        assert doc["seeds"] == list(seeds(stage, i, j))
    metrics, registered = validate(ds, bank, budget)
    motion, more = audit_moves(ds, exposure, movement)
    assert set(registered) == {
        x["family"] + "/" + x["tile"] for x in export(actor)["S"]
    }
    assert actor.steps == budget
    if mode in COMP + ABLATE or mode in ("full", "risk", "legacy"):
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
    if mode in ("reuse", "count_base"):
        assert not registered and not metrics["development"]
    if mode == "no_use":
        assert not metrics["reuse"]
    metrics["multi_project"] = sum(
        r["menu"].get("projects", 0) > 1 for d in ds for r in d["records"]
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
    if p.with_suffix(".repeat" if repeat else ".json").exists():
        assert get(p)[0]["identity"] == list(args[:4])
        if repeat:
            assert load(p.with_suffix(".repeat"))["meta"] == digest(
                p.with_suffix(".json")
            )
        return
    start = time.monotonic()
    bank = {}
    exposure = {}
    parent = None
    if stage == "target":
        parent_path = path("donor", i, "cold", "full")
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
        blob = p.with_suffix(".gz")
        if blob.exists():
            assert gzip.decompress(blob.read_bytes()) == raw
        else:
            with tempfile.NamedTemporaryFile(dir=p.parent) as f:
                f.write(gzip.compress(raw, compresslevel=2, mtime=0))
                f.flush()
                os.link(f.name, blob)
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


def pilot_task(t):
    arm, mode = t
    donor = load(ROOT / "preflight-donor.json")
    bank = select(donor["bank"], arm, 0)
    cost = donor["motion"] if "K" in arm else {}
    ds, m = raw_online("pilot", 0, arm, mode, bank, cost, 840)
    return dict(
        arm=arm,
        mode=mode,
        steps=m["metrics"]["steps"],
        trace=sha256(encode(ds)).hexdigest(),
        maps=m["maps"],
    )


def preflight():
    verify_algorithm()
    ds, m = raw_online("smoke", 0, "cold", "full", {}, {}, 840)
    publish(ROOT / "preflight-donor.json", m)
    with ProcessPoolExecutor(max_workers=20) as pool:
        rows = list(pool.map(pilot_task, ARMS))
    assert len(rows) == len(ARMS)
    publish(ROOT / "preflight.json", dict(rows=rows, runner=digest(Path(__file__))))


def freeze():
    verify_algorithm()
    validate_inputs()
    assert load(ROOT / "preflight.json")["runner"] == digest(Path(__file__))
    assert all(
        digest(DEV / k) == v for k, v in load(DEV / "receipt.json")["files"].items()
    )
    files = [
        DOC / "protocol.md",
        DOC / "novelty.md",
        ROOT / "algorithm.json",
        Path(__file__),
        ROOT / "preflight.json",
        ROOT / "preflight-donor.json",
        Path("experiments/stats_icml_final_v29.py"),
        Path("experiments/check_icml_final_v29.py"),
        Path("scripts/icml_final_v29.sh"),
        Path("tests/test_icml_final_v29.py"),
        DEV / "receipt.json",
        DEV / "panel.json",
    ]
    ids = set()
    for stage in ("smoke", "pilot", "donor", "target", "panel"):
        for i in range(N):
            for j in range(BUDGET):
                x = hash((seeds(stage, i, j)[0], 1)) % (2**31 - 1)
                assert x not in ids
                ids.add(x)
    publish(
        ROOT / "lock.json",
        dict(
            timestamp=datetime.datetime.now().astimezone().isoformat(),
            files={str(p): digest(p) for p in files},
            python=sys.version,
            exe=sys.executable,
            host=platform.node(),
            device="CPU",
            workers=WORKERS,
            threads=1,
            arms=list(map(list, ARMS)),
            budget=BUDGET,
            roots=N,
            world_ids=len(ids),
            algorithm=ALGORITHM,
        ),
    )


def check_lock():
    verify_algorithm()
    assert all(
        digest(Path(f)) == h for f, h in load(ROOT / "lock.json")["files"].items()
    )


def run(stage):
    check_lock()
    previous = {"donor": None, "target": "donor", "panel": "target"}[stage]
    arms = {"donor": [("cold", "full")], "target": ARMS, "panel": [("panel", "held")]}[
        stage
    ]
    if previous:
        gate = load(ROOT / (previous + ".json"))
        assert gate["lock"] == digest(ROOT / "lock.json")
        assert all(digest(Path(p + ".json")) == h for p, h in gate["hashes"].items())
        if stage == "panel":
            assert load(ROOT / "online-audit.json")["target"] == digest(
                ROOT / "target.json"
            )
    tasks = [(stage, i, a, m) for i in range(N) for a, m in arms]
    (ROOT / stage).mkdir(exist_ok=True)
    for repeat in (False, True):
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            list(pool.map(job, [(*t, repeat) for t in tasks]))
    if previous:
        maps = set(load(ROOT / (previous + ".json"))["maps"])
    else:
        maps = set(load(DEV / "panel.json")["maps"])
        maps.update(load(ROOT / "preflight-donor.json")["maps"])
        for row in load(ROOT / "preflight.json")["rows"]:
            maps.update(row["maps"])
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
    action = sys.argv[1]
    if action == "preflight":
        preflight()
    elif action == "freeze":
        freeze()
    else:
        run(action)
