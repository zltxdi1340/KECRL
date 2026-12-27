"""Descriptive support of the v36 public logs. No test labels or simulator calls."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from experiments import mars_wood_v36 as w
from experiments.mars_access_panel_v35 import observations, CELLS
from experiments.stats_mars_icml_v25 import contrast

v = w.v
AUDIT = "e4497b149d1119cc61916e9ce83656fe775e3b09fec997247f6bada6450fe5ca"


def support(group):
    prefix, *branches = group
    n0 = observations(w.read("open", prefix))
    out = {}
    for row in branches:
        data = w.read("open", row)
        n = n0 + observations(data)
        counts = [sum(n[z, t, y] for y in (0, 1)) for z, t in CELLS]
        out[row["arm"]] = dict(
            cells=counts, covered=sum(c > 0 for c in counts), samples=sum(counts)
        )
    return out


def main(mode):
    if not __debug__ or mode not in ("check", "publish"):
        raise ValueError(mode)
    p = w.OUT / "open"
    assert v.digest(p / "audit.json") == AUDIT and v.load(
        p / "design.json"
    ) == w.design("open")
    assert v.load(p / "audit.json")["gate"] == v.digest(p / "gate.json")
    gate = v.load(p / "gate.json")
    assert gate["design"] == v.digest(p / "design.json")
    assert gate["maps"] == w.maps_for("open", gate["rows"])
    n = len(w.ARMS) + 1
    with ProcessPoolExecutor(6) as pool:
        rows = list(
            pool.map(
                support,
                [gate["rows"][i : i + n] for i in range(0, len(gate["rows"]), n)],
            )
        )
    assert len(rows) == 32
    stats = {
        m: dict(
            covered=sum(r[m]["covered"] for r in rows),
            samples=sum(r[m]["samples"] for r in rows),
            by_cell=[sum(r[m]["cells"][i] > 0 for r in rows) for i in range(16)],
        )
        for m in w.ARMS
    }
    pairs = {
        a + "-" + b: contrast([r[a]["covered"] - r[b]["covered"] for r in rows])
        for a, b in [("memory", "full"), ("full", "no_reuse"), ("wood", "no_reuse")]
    }
    report = dict(
        audit=AUDIT,
        script=v.digest(Path(__file__)),
        rows=rows,
        stats=stats,
        pairs=pairs,
    )
    path = w.OUT / "support.json"
    if mode == "publish":
        v.publish(path, report)
    assert v.load(path) == report
    print("OK", v.digest(path), stats, pairs)


if __name__ == "__main__":
    main(sys.argv[1])
