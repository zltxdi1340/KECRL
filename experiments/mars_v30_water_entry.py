"""Identify the last transition from dry land before the first natural call."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments.mars_v30_causal import (
    OUT,
    read,
    load,
    records,
    digest,
    publish,
    confirm,
)


def entry(row):
    i, t = row["root"], row["t"]
    ds = read(i, "natural")
    start = None
    for s, l, o, r in records(ds):
        if s == l["offset"]:
            start = None
        if s == t:
            assert o["here"] == row["natural"]["here"]
            if start:
                assert start["life"] == l["j"] and o["here"] == "water"
            return dict(
                root=i,
                t=t,
                here=o["here"],
                surrounded=set(o["near"].values()) == {"water"},
                entry=start,
                first_use=r["d"]["family"] + "/" + r["d"]["tile"],
            )
        for index, e in enumerate(r["events"], 1):
            after = e["after"]
            if after["here"] != "water":
                start = None
            elif o["here"] != "water":
                start = dict(
                    life=l["j"],
                    step=s + index,
                    kind=r["d"]["kind"],
                    family=r["d"].get("family"),
                    tile=r["d"].get("tile"),
                    action=e["request"],
                )
            o = after
    raise ValueError("missing decision")


def compute():
    confirm()
    path = OUT / "anchor-audit.json"
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(entry, load(path)["rows"]))
    return dict(rows=rows, source=digest(Path(__file__)), anchor=digest(path))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    publish(OUT / "entry.json", compute())
