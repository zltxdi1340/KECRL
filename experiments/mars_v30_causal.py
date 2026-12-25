"""Paired external interventions with the released controller and its existing mask."""

import os, sys, datetime, platform, inspect, types, json, gzip, tempfile, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
from experiments import icml_v30 as v
from experiments import icml_v30_dev as dev
from experiments.check_icml_v30 import LOCK
from experiments.icml_v30_forks import records
from experiments.icml_v30 import load, encode, digest, publish
from src.algorithms.mars_marginal_v30 import Marginal

NAME = "mars-v30-causal-20261225"
OUT = Path("results") / NAME
N = 48
WORKERS = 24
ARMS = ("natural", "skip", "off", "base")
RECEIPT = "2b6ee2b3fc9216ed4123f752fae3f5f701b7e6800ed1938aa0969a89967bc46d"


def seeds(stage, i, j):
    assert 0 <= i < N and 0 <= j < 4200
    n = ("online", "panel").index(stage) * 1000000 + 10000 * i
    return 2134000000 + n + j, 220000000 + n, 230000000 + n + j


def rebind(f):
    # The identical bytecode and defaults, with only the world stream changed.
    return types.FunctionType(
        f.__code__, dict(f.__globals__, seeds=seeds), f.__name__, f.__defaults__
    )


execute, cases, panel_checks = map(rebind, (dev.execute, dev.cases, v.panel_checks))


def files():
    assert v.confirm() == LOCK and digest(v.OUT / "receipt.json") == RECEIPT
    paths = [
        Path(__file__),
        Path("docs") / NAME / "design.md",
        Path("experiments/check_icml_v30.py"),
        v.OUT / "receipt.json",
        v.OUT / "lock.json",
    ]
    return {str(p): digest(p) for p in paths}


def confirm():
    a = load(OUT / "lock.json")
    assert (
        files() == a["files"]
        and sys.executable == a["exe"]
        and sys.version == a["version"]
    )
    return digest(OUT / "lock.json")


def anchor(ds):
    return next((t for t, _, _, r in records(ds) if r["d"]["kind"] == "reuse"), None)


def prefix(ds, t):
    if t is None:
        return sha256(encode(ds)).hexdigest()
    h = sha256()
    for s, l, o, r in records(ds):
        if s == l["offset"]:
            h.update(encode([l["j"], l["map_sha"], l["seeds"], l["initial"]]))
        if s == t:
            # The eligibility mask changes keep, but not the offers.
            h.update(encode([s, o, r["menu"]["hard"]]))
            return h.hexdigest()
        h.update(encode(r))
    raise ValueError("anchor not reached")


def intervene(a, t, arm):
    if arm not in ("skip", "off") or t is None:
        return
    choose = a.choose

    def controlled(o, left):
        mask = a.steps == t or (arm == "off" and a.steps > t)
        assert a.rule == "joint"
        try:
            if mask:
                a.rule = "no_use"
            d = choose(o, left)
            if mask:
                assert d["kind"] != "reuse"
            return d
        finally:
            a.rule = "joint"

    a.choose = controlled


def path(i, m):
    return OUT / f"{i}-{m}.gz"


def read(i, m):
    p = path(i, m)
    meta = load(p.with_suffix(".json"))
    assert meta["sha"] == digest(p) and meta["lock"] == digest(OUT / "lock.json")
    return json.loads(gzip.decompress(p.read_bytes()))


def write(i, m, ds, t, lock):
    p = path(i, m)
    raw = encode(ds)
    if not p.exists():
        with tempfile.NamedTemporaryFile(dir=OUT) as f:
            f.write(gzip.compress(raw, mtime=0, compresslevel=2))
            f.flush()
            os.link(f.name, p)
    assert raw == gzip.decompress(p.read_bytes())
    publish(
        p.with_suffix(".json"),
        dict(sha=digest(p), lock=lock, anchor=t, maps=[l["map_sha"] for l in ds]),
    )


def validate(ds, i, m):
    assert all(l["seeds"] == list(seeds("online", i, j)) for j, l in enumerate(ds))
    metrics, reg = v.validate(ds, {}, 4200)
    v.audit_moves(ds, {}, "full")
    if m in ("base", "off"):
        assert metrics["calls"] == 0
    if m == "base":
        assert metrics["development"] == 0
    return metrics, reg


def job(task):
    i, m = task
    start = time.monotonic()
    lock = confirm()
    t = None
    with tempfile.TemporaryDirectory(dir="tmp") as f:
        if m == "panel":
            assert load(OUT / "online.json")["lock"] == lock
            ds = list(cases(Path(f), "panel", i))
            panel_checks(ds, i)
        else:
            a = Marginal(
                seeds("online", i, 0)[1], practice=m != "base", base=m == "base"
            )
            if m in ("skip", "off"):
                ref = read(i, "natural")
                t = anchor(ref)
                intervene(a, t, m)
            ds = list(execute(Path(f), "online", i, a))
            met, reg = validate(ds, i, m)
            assert set(reg) == {r["family"] + "/" + r["tile"] for r in v.export(a)["S"]}
            if m in ("skip", "off"):
                assert prefix(ds, t) == prefix(ref, t)
                assert anchor(ds) is None or (t is not None and anchor(ds) > t)
            else:
                t = anchor(ds)
        write(i, m, ds, t, lock)
    print(i, m, round(time.monotonic() - start, 2), flush=True)


def gate(stage):
    lock = confirm()
    rec = load(v.OUT / "receipt.json")
    for name in ("online.json", "panel.json", "pilot.json"):
        assert digest(v.OUT / name) == rec["files"][name]
    excluded = v.exclusions()
    for name in ("online.json", "panel.json"):
        excluded.update(load(v.OUT / name)["maps"])
    for r in load(v.OUT / "pilot.json")["rows"]:
        excluded.update(r["maps"])
    maps, items = {}, {}
    if stage == "panel":
        excluded.update(load(OUT / "online.json")["maps"])
    for i in range(N):
        for m in ("panel",) if stage == "panel" else ARMS:
            p = path(i, m)
            meta = load(p.with_suffix(".json"))
            assert meta["lock"] == lock and meta["sha"] == digest(p)
            for j, h in enumerate(meta["maps"]):
                assert maps.setdefault((i, j), h) == h
            for f in [p, p.with_suffix(".json")]:
                items[f.name] = digest(f)
    assert len(maps) == len(set(maps.values())) and excluded.isdisjoint(maps.values())
    publish(
        OUT / (stage + ".json"),
        dict(lock=lock, files=items, maps=sorted(maps.values())),
    )
    print(stage, len(maps), flush=True)


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "lock.json").exists():
        publish(
            OUT / "lock.json",
            dict(
                files=files(),
                version=sys.version,
                exe=sys.executable,
                host=platform.node(),
                workers=WORKERS,
                device="CPU",
                optimizer=None,
                roots=N,
                time=datetime.datetime.now().astimezone().isoformat(),
            ),
        )
    print("lock", confirm(), flush=True)
    for stage, batches in [
        ("online", [("natural", "base"), ("skip", "off")]),
        ("panel", [("panel",)]),
    ]:
        if not (OUT / (stage + ".json")).exists():
            with ProcessPoolExecutor(WORKERS) as pool:
                for modes in batches:
                    list(pool.map(job, [(i, m) for i in range(N) for m in modes]))
        gate(stage)
    publish(
        OUT / "receipt.json",
        dict(
            lock=confirm(),
            steps=N * (4200 * 4 + 80),
            online=digest(OUT / "online.json"),
            panel=digest(OUT / "panel.json"),
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
