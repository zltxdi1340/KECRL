"""Account for all paid steps, including failed and never-used projects."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments import mars_v30_causal as c
from experiments.mars_v30_causal import OUT, load, publish, v, digest


def ledger(ds):
    by = defaultdict(Counter)
    for t, _, _, r in c.records(ds):
        d = r["d"]
        k = d["kind"]
        if k not in ("practice", "check", "reuse"):
            continue
        key = d["family"] + "/" + d["tile"]
        acc = by[key]
        n = len(r["events"])
        if k == "reuse":
            assert 0 < acc["registered"] <= t
            acc.setdefault("called", t + 1)
            acc["calls"] += 1
        else:
            assert not acc["registered"]
            acc.setdefault("started", t + 1)
            if r["result"].get("registered"):
                assert k == "check"
                acc["registered"] = t + n
        acc[k] += n
    return {k: dict(vals) for k, vals in by.items()}


def collect(task):
    role, i = task
    if role == "history":
        ds = v.read("online", i, "v30")
        original = load(v.OUT / "rows.json")["rows"][i]["v30"]
    else:
        ds = c.read(i, "natural")
        original = load(OUT / "paired-rows.json")["rows"][i]["natural"]["metrics"]
    row = ledger(ds)
    for k in ("practice", "check", "reuse", "calls"):
        assert sum(x.get(k, 0) for x in row.values()) == original[k]
    assert sum("registered" in x for x in row.values()) == original["new"]
    return row


def summarize(rows):
    groups = defaultdict(Counter)
    for r in rows:
        for key, item in r.items():
            group = (
                "called"
                if "called" in item
                else "unused" if "registered" in item else "unqualified"
            )
            for k in (group, key, "total"):
                a = groups[k]
                a["projects"] += 1
                a["qualified"] += "registered" in item
                a["used"] += "called" in item
                for f in ("practice", "check", "reuse", "calls"):
                    a[f] += item.get(f, 0)
    return groups


def compute():
    lock = c.confirm()
    assert digest(OUT / "paired-rows.json") == load(OUT / "paired-summary.json")["rows"]
    result = dict(code=digest(Path(__file__)), lock=lock)
    with ProcessPoolExecutor(8) as pool:
        for role in ("history", "paired"):
            rows = list(pool.map(collect, [(role, i) for i in range(48)]))
            result[role] = dict(rows=rows, groups=summarize(rows))
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    publish(OUT / "costs.json", compute())
