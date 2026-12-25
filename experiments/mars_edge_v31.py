"""Post-pilot paired station checks and independent open development streams."""

import types, tempfile, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments import mars_tech_stream_v31 as stream, mars_tech_v31 as lab
from experiments.mars_tech_v31 import load, digest, publish
from src.environments.mars_edge_v31 import station_pair, DIRECTIONS
from src.skills.mars_edge_v31 import ScopedTechnology, certify

OUT = lab.OUT / "scoped"
N = stream.N


def seeds(stage, i, j):
    assert stage == "open" and 0 <= i < N and 0 <= j < 4200
    return 2137000000 + i * 10000 + j, 330000000 + i, 340000000 + i * 10000 + j


def tasks(skills):
    return [
        (2136800000 + 8 * i + 2 * n + j, k, d, j)
        for i, (k, r) in enumerate(sorted(skills.rules.items()))
        if r.stations
        for n, d in enumerate(DIRECTIONS)
        for j in range(2)
    ]


def pair(task):
    seed, key, side, j = task
    s = stream.restored()
    r = s.rules[key]
    row = dict(seed=seed, key=key, side=side, rep=j)
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        for name in ("center", "boundary"):
            lab.v.original.seed_world(seed)
            life = station_pair(
                Path(folder) / name,
                seed,
                side,
                name == "boundary",
                j,
                dict(r.requires),
                r.stations,
            )
            a = life.observation()
            assert row.setdefault("map_sha", life.initial) == life.initial
            action = s.offers(a)[key]
            b = life.act(action)
            row[name] = dict(before=a, action=action, after=b)
    return row


def restored():
    s = stream.restored()
    data = load(OUT / "pairs.json")
    valid = certify(s, data["rows"])
    assert sorted([k, d[0]] for k, d in valid) == data["valid"]
    return ScopedTechnology(s, valid)


def bind(f, **changes):
    return types.FunctionType(
        f.__code__, dict(f.__globals__, **changes), f.__name__, f.__defaults__
    )


execute = bind(stream.original_execute, seeds=seeds)
check_stream = bind(stream.check_stream, seeds=seeds)


def job(i):
    return bind(
        stream.job,
        OUT=OUT,
        restored=restored,
        seeds=seeds,
        execute=execute,
        check_stream=check_stream,
    )(i)


def bindings():
    return {
        **stream.bindings(),
        **{
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path("src/skills/mars_edge_v31.py"),
                Path("src/environments/mars_edge_v31.py"),
                stream.OUT / "rows.json",
                Path("docs") / lab.ID / "scope.md",
            )
        },
    }


def excluded():
    known = lab.excluded()
    for name in ("discover", "qualify", "transfer"):
        lab.audit_maps(load(lab.OUT / (name + ".json"))["rows"], known)
    for row in load(stream.OUT / "rows.json")["rows"]:
        known.update(row["maps"])
    return known


def run():
    start = time.monotonic()
    files = bindings()
    OUT.mkdir(exist_ok=True)
    publish(
        OUT / "design.json",
        dict(
            files=files,
            python=sys.executable,
            device="CPU",
            optimizer=None,
            workers=N,
            steps=stream.BUDGET,
        ),
    )
    s = stream.restored()
    with ProcessPoolExecutor(N) as pool:
        rows = list(pool.map(pair, tasks(s)))
    known = excluded()
    lab.audit_maps(rows, known)
    valid = certify(s, rows)
    publish(
        OUT / "pairs.json", dict(rows=rows, valid=sorted([k, d[0]] for k, d in valid))
    )
    print(
        "paired", len(rows), len(valid), round(time.monotonic() - start, 2), flush=True
    )
    with ProcessPoolExecutor(N) as pool:
        rows = list(pool.map(job, range(N)))
    maps = [m for r in rows for m in r["maps"]]
    assert (
        len(set(maps)) == len(maps) and known.isdisjoint(maps) and files == bindings()
    )
    publish(
        OUT / "rows.json",
        dict(
            rows=rows,
            design=digest(OUT / "design.json"),
            pairs=digest(OUT / "pairs.json"),
        ),
    )
    print("open", len(maps), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
