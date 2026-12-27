"""Conditional predictions on common, held-out native one-step tests by world."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean
import sys
from time import monotonic

from experiments import mars_worlds_v37 as m
from experiments.mars_worlds_v37 import panel, v


def index(stage, i):
    assert 0 <= i < m.STAGES[stage][0]
    return {"preflight": 270, "open": 280}[stage] + i


def cases(task):
    stage, i = task
    make = partial(m.make_life, m.world_for(i))
    return m.bind(panel.cases, life_for=make)(index(stage, i))


def score(row, labels, stage):
    i = row["i"]
    assert row["world"] == m.world_for(i)
    assert len(labels) == 64
    for j, item in enumerate(labels):
        z, t = panel.CELLS[j // 4]
        assert (item["i"], item["z"], item["t"]) == (index(stage, i), z, t)
        assert item["seed"] == 2144000000 + 10000 * index(stage, i) + j
        assert panel.event(item["before"], item["after"], "do", set()) == (
            z,
            t,
            item["y"],
        )
    result = {}
    assert tuple(row["scores"]) == m.ARMS
    for a, r in row["scores"].items():
        assert len(r["cells"]) == 16 and all(
            type(k) is int and k >= 0 for c in r["cells"] for k in c
        )
        p = [(h + 1) / (f + h + 2) for f, h in r["cells"]]
        covered = sum(f + h > 0 for f, h in r["cells"])
        assert covered == r["covered"]
        result[a] = dict(
            covered=covered,
            held=sum(f + h > 0 and j % 4 != 0 for j, (f, h) in enumerate(r["cells"])),
            contrasts=r["metrics"]["new_minerals"],
            wood_calls=r["wood_calls"],
            brier=mean((p[j // 4] - item["y"]) ** 2 for j, item in enumerate(labels)),
        )
    return result


def summary(rows):
    pairs = (
        ("full", "no_reuse"),
        ("full", "other"),
        ("wood", "no_reuse"),
        ("memory", "no_reuse"),
        ("memory", "full"),
    )
    keys = tuple(rows[0]["full"])
    return dict(
        means={a: {k: mean(r[a][k] for r in rows) for k in keys} for a in m.ARMS},
        differences={
            a
            + "-"
            + b: {k: m.contrast([r[a][k] - r[b][k] for r in rows]) for k in keys}
            for a, b in pairs
        },
    )


def run(stage, mode):
    if not __debug__ or mode not in ("run", "check", "replay"):
        raise ValueError(mode)
    start = monotonic()
    folder = m.OUT / stage
    cfg = m.design(stage)
    assert cfg == v.load(folder / "design.json")
    gate = v.load(folder / "gate.json")
    assert gate["design"] == v.digest(folder / "design.json")
    assert gate["maps"] == m.maps_for(stage, gate["rows"])
    audit = v.load(folder / "audit.json")
    assert audit["gate"] == v.digest(folder / "gate.json")
    audit_sha = v.digest(folder / "audit.json")
    path = folder / "panel.json"
    if mode == "check":
        labels = v.load(path)["labels"]
    else:
        with ProcessPoolExecutor(cfg["workers"]) as pool:
            labels = list(pool.map(cases, [(stage, i) for i in range(cfg["n"])]))
    known = m.exclude(stage) | set(gate["maps"])
    if stage == "open":
        known.update(
            item["map_sha"]
            for group in v.load(m.OUT / "preflight/panel.json")["labels"]
            for item in group
        )
    maps = [item["map_sha"] for group in labels for item in group]
    assert len(set(maps)) == len(maps) == cfg["n"] * 64 and known.isdisjoint(maps)
    assert len(audit["rows"]) == len(labels) == cfg["n"]
    assert [r["i"] for r in audit["rows"]] == list(range(cfg["n"]))
    rows = [score(r, l, stage) for r, l in zip(audit["rows"], labels)]
    results = {z: summary(rows[i :: len(m.WORLDS)]) for i, z in enumerate(m.WORLDS)}
    out = dict(audit=audit_sha, labels=labels, rows=rows, results=results)
    assert m.design(stage) == cfg and v.digest(folder / "audit.json") == audit_sha
    if mode == "run":
        v.publish(path, out)
    assert v.load(path) == out
    print(
        "OK",
        mode,
        stage,
        "panel",
        len(maps),
        "elapsed_s",
        monotonic() - start,
        v.digest(path),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
