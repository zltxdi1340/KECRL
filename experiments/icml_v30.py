"""New blinded scoring panel for the marginal practice and probe comparison."""

import ast, datetime, gzip, inspect, json, os, platform, sys, tempfile, random, time
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from statistics import mean
from experiments import icml_final_v29 as original
from experiments import icml_v30_dev as dev
from experiments.icml_v30_dev import (
    KEY,
    PANELS,
    load,
    encode,
    digest,
    publish,
    validate,
    export,
    audit_moves,
    seeds,
    execute,
    cases,
)
from experiments.stats_mars_transfer_v26 import score
from experiments.stats_mars_icml_v25 import holm, contrast
from src.algorithms.mars_marginal_v30 import Marginal

ID = "icml-v30-20261225"
OUT = Path("results") / ID / "formal"
OLD = Path("results/icml-v29-factorial-20261224")
N = 48
WORKERS = 28
CONTROLS = ("full", *original.COMP, "count_random", "eager")
ARMS = ("v30", "probe_only", "practice_only", "probe_base", *CONTROLS)


class RandomDevelopment(original.Recheck):
    def rank(self, hard, left):
        winner = super().rank(hard, left)
        if winner["kind"] != "practice":
            return winner
        pool = {}
        for x in hard:
            if x["kind"] == "practice":
                pool.setdefault((x["tile"], x["family"]), []).append(x)
        rng = random.Random(f"practice/{self.coin_seed}/{self.steps}")
        return rng.choice(pool[rng.choice(sorted(pool))])


def agent(stage, i, arm):
    assert arm in ARMS and 0 <= i < N and stage in ("pilot", "online")
    seed = seeds(stage, i, 0)[1]
    if arm == "count_random":
        a = RandomDevelopment(seed, "cold", {}, {})
        a.rule = "count_joint"
        return a
    if arm == "eager":
        a = original.controller(seed, "cold", "full", {}, {})
        a.rule = "eager"
        return a
    if arm in CONTROLS:
        return original.controller(seed, "cold", arm, {}, {})
    return Marginal(
        seed,
        probe=arm != "practice_only",
        practice=arm in ("practice_only", "v30"),
        base=arm == "probe_base",
    )


def dev_receipt():
    maps = {}
    raw = {}
    for i in range(dev.N):
        tags = [
            *dev.MODES,
            "panel",
            *(
                k + "-" + m
                for k in ("accepted", "declined")
                for m in ("now", "alternative", "direct", "defer", "delay")
            ),
        ]
        for m in tags:
            p = dev.OUT / f"{i}-{m}.gz"
            meta = load(p.with_suffix(".json"))
            assert meta["sha"] == digest(p)
            raw[p.name] = meta["sha"]
            for j, h in enumerate(meta["maps"]):
                assert maps.setdefault((m == "panel", i, j), h) == h
    assert len(set(maps.values())) == len(maps)
    return dict(
        maps=sorted(maps.values()),
        raw=raw,
        files={
            p.name: digest(p) for p in sorted(dev.OUT.iterdir()) if p.suffix != ".gz"
        },
    )


def exclusions():
    known = set(load(original.ROOT / "panel.json")["maps"])
    for stage in ("online", "panel"):
        known.update(load(OLD / (stage + ".json"))["maps"])
    for r in load(OLD / "pilot.json")["rows"]:
        known.update(r["maps"])
    devmaps = load(OUT / "development.json")["maps"]
    assert known.isdisjoint(devmaps)
    return known.union(devmaps)


def bindings():
    original.check_lock()
    for f in (execute, cases):
        assert ast.dump(ast.parse(inspect.getsource(f))) == ast.dump(
            ast.parse(inspect.getsource(getattr(original, f.__name__)))
        )
    files = [
        Path(__file__),
        Path("docs") / ID / "protocol.md",
        Path("tests/test_icml_v30.py"),
        original.ROOT / "lock.json",
        original.ROOT / "panel.json",
        original.ROOT / "receipt.json",
        *(OLD / f for f in ("online.json", "panel.json", "pilot.json")),
        Path("experiments/stats_mars_transfer_v26.py"),
        Path("experiments/stats_mars_icml_v25.py"),
        Path("src/algorithms/mars_marginal_v30.py"),
        OUT / "development.json",
        *(
            Path("experiments") / ("icml_v30_" + m + ".py")
            for m in ("dev", "forks", "delay", "questions")
        ),
        Path("experiments/stats_icml_v30_dev.py"),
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
    OUT.mkdir(parents=True, exist_ok=True)
    publish(OUT / "development.json", dev_receipt())
    files = bindings()
    with ProcessPoolExecutor(len(ARMS)) as pool:
        pre = list(pool.map(pilot, ARMS))
    maps = {}
    for r in pre:
        for j, h in enumerate(r["maps"]):
            assert maps.setdefault(j, h) == h
    assert len(maps) == len(set(maps.values())) and exclusions().isdisjoint(
        maps.values()
    )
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
                arms=list(ARMS),
                budget=4200,
                optimizer=None,
                pilot=digest(OUT / "pilot.json"),
                time=datetime.datetime.now().astimezone().isoformat(),
            ),
        )
    print("locked", confirm(), flush=True)


def file(stage, i, arm):
    return OUT / stage / f"{i}-{arm}.gz"


def job(task):
    stage, i, arm, repeat = task
    started = time.monotonic()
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
    print(tag, stage, i, arm, round(time.monotonic() - started, 3), flush=True)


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
    excluded = exclusions()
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


def differences(r):
    x = {m: r[m]["auc"] for m in ARMS}
    return {
        **{m: x[m] - x["v30"] for m in CONTROLS},
        "practice": x["probe_only"] - x["v30"],
        "probe": x["practice_only"] - x["v30"],
        "library": x["probe_base"] - x["v30"],
    }


def summarize(rows):
    assert len(rows) == N
    diffs = [differences(r) for r in rows]
    tests = {k: contrast([x[k] for x in diffs], True) for k in diffs[0]}
    for k, p in holm({k: d["p"] for k, d in tests.items()}).items():
        d = tests[k]
        d.update(holm=p, passed=bool(p < 0.05 and d["lo"] > 0 and d["mean"] >= 0.005))
    keys = (
        "auc",
        "initial",
        "early",
        "mid",
        "late",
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
        "lives",
        "care",
        "walk",
        "wait",
        "stocked",
    )
    return dict(
        tests=tests,
        overall=all(tests[m]["passed"] for m in CONTROLS),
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
    assert dev_receipt() == load(OUT / "development.json")
    publish(
        OUT / "receipt.json",
        dict(
            steps=N * (4200 * len(ARMS) + 80),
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
