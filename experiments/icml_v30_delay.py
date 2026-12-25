"""One-decision deferral with the same tie procedure as the long deferral."""

import tempfile
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from experiments.icml_v30_forks import (
    Branch,
    read,
    anchors,
    execute,
    prefix,
    validate,
    audit_moves,
    save,
    OUT,
    N,
    H,
    STRATA,
    digest,
    publish,
    v,
)
from experiments.stats_icml_v30_dev import branch, contrast, load, mean


class Delay(Branch):
    def block(self, x):
        return self.steps == self.a["t"] and super().block(x)


def run(task):
    k, i = task
    base = read(i, "u")
    a = anchors(base)[k]
    t = a["t"]
    ds = []
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        for l in execute(Path(folder), "diagnosis", i, Delay(i, a, "defer")):
            ds.append(l)
            end = l["offset"] + l["steps"]
            if end >= t + H:
                break
    ref = load(OUT / f"{i}-{k}-defer.anchor")
    assert prefix(ds, t) == prefix(base, t) == ref["prefix"]
    validate(ds, {}, end)
    audit_moves(ds, {}, "full")
    save(i, k + "-delay", ds)
    return branch(ds, read(i, "panel"), ref, "delay")


if __name__ == "__main__":
    v.check_lock()
    publish(
        OUT / "delay-design.json",
        dict(
            code=digest(Path(__file__)),
            forks=digest(OUT / "branch.json"),
            base=digest(OUT / "rows.json"),
        ),
    )
    prev = load(OUT / "rows.json")["rows"]
    with ProcessPoolExecutor(24) as pool:
        rows = list(pool.map(run, [(k, i) for k in STRATA for i in range(N)]))
    out = {}
    for j, k in enumerate(STRATA):
        arr = rows[j * N : (j + 1) * N]
        out[k] = {
            f: contrast([r[f] - p[k]["results"]["now"][f] for r, p in zip(arr, prev)])
            for f in ("half", "end")
        }
        out[k]["practice"] = mean(r["practice"] for r in arr)
    publish(OUT / "delay.json", dict(rows=rows, diff=out))
    print(out)
