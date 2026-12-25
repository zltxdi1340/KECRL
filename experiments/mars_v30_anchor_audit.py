"""Post-hoc state inspection for the diagnostic's first natural calls."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
from statistics import mean
from experiments import mars_v30_causal as c
from experiments.mars_v30_causal import OUT, records, load, publish, digest


def inspect_arm(ds, t):
    previous = None
    start = None
    delayed = None
    spent = Counter()
    per_life = Counter()
    for s, l, o, r in records(ds):
        d = r["d"]
        if s < t:
            previous = r
            continue
        if s == t:
            start = dict(
                j=l["j"],
                here=o["here"],
                near=o["near"],
                prior=previous["d"]["kind"],
                prior_tile=previous["d"].get("tile"),
                just_registered=bool(previous["result"].get("registered")),
                first=d["kind"],
                outside=max(
                    [0.0] + [x[-1] for x in r["menu"]["hard"] if x[0] != "reuse"]
                ),
            )
        if d["kind"] == "reuse" and delayed is None:
            delayed = s - t
        if s < t + 210:
            n = min(len(r["events"]), t + 210 - s)
            spent[d["kind"]] += n
            per_life[l["j"]] += n
    assert sum(spent.values()) == 210
    return dict(**start, delay=delayed, spent=spent, first_life=per_life[start["j"]])


def audit(i):
    ds = c.read(i, "natural")
    t = c.anchor(ds)
    if t is None:
        return
    out = {
        m: inspect_arm(ds if m == "natural" else c.read(i, m), t)
        for m in ("natural", "skip", "off")
    }
    assert all(out[m]["first"] == "wait" for m in ("skip", "off")) == (
        out["natural"]["outside"] <= 0.0
    )
    return dict(root=i, t=t, **out)


def compute():
    c.confirm()
    with ProcessPoolExecutor(8) as pool:
        rows = [d for d in pool.map(audit, range(c.N)) if d is not None]
    stats = {
        m: dict(
            wait=mean(r[m]["spent"]["wait"] for r in rows),
            no_call=sum(r[m]["delay"] is None for r in rows),
            by_next=sum(r[m]["delay"] == 1 for r in rows),
            by_210=sum(r[m]["delay"] is not None and r[m]["delay"] < 210 for r in rows),
        )
        for m in ("natural", "skip", "off")
    }
    return dict(
        source=digest(Path(__file__)),
        receipt=digest(OUT / "receipt.json"),
        rows=rows,
        stats=stats,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    publish(OUT / "anchor-audit.json", compute())
