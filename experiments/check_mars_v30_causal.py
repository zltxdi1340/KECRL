"""Read-only verification of the published attribution and diagnostic arms."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
from collections import Counter
import numpy as np

from experiments import mars_v30_causal as c
from experiments import analyze_mars_v30_causal as audit
from experiments.check_icml_v30 import reconstruct, close
from experiments.mars_v30_causal import OUT, digest, load, v

LOCK = "3bfe2f6cae36a0ef351a1238a5bb6f2f0f36efbbfcd876504822ee81659bbbdb"
READER = "18b61f031d5b6ad9bf95923d89034c4aa39bf918fb75f513a802938b849362d6"


def snapshot(ds, panel, step):
    n, h = Counter(), Counter()
    for life in ds:
        for t, a, z, f, y, *_ in life["evidence"]:
            if t <= step:
                n[a, z, f] += 1
                h[a, z, f] += y

    def loss(p):
        k = (p["kind"], p["tile"], p["field"])
        return ((1 + h[k]) / (2 + n[k]) - p["y"]) ** 2

    return mean(map(loss, panel))


def verify(task):
    i, r = task
    panel = c.read(i, "panel")
    c.panel_checks(panel, i)
    for m in c.ARMS:
        ds = c.read(i, m)
        c.validate(ds, i, m)
        met = r[m]["metrics"]
        for k, val in reconstruct(ds, panel).items():
            close(met[k], val)
        if m == "natural":
            natural = ds
            assert c.anchor(ds) == r["t"]
        if m in ("skip", "off"):
            assert c.prefix(ds, r["t"]) == c.prefix(natural, r["t"])
        if m != "base" and r["t"] is not None:
            for horizon, values in r[m]["windows"].items():
                close(snapshot(ds, panel, r["t"] + int(horizon)), values["brier"])
    return i


def check():
    assert c.confirm() == LOCK and digest(Path(audit.__file__)) == READER
    receipt = load(OUT / "receipt.json")
    assert receipt["lock"] == LOCK and receipt["steps"] == 810240
    prev = v.exclusions()
    for stage in ("online", "panel"):
        prev.update(load(v.OUT / (stage + ".json"))["maps"])
    for row in load(v.OUT / "pilot.json")["rows"]:
        prev.update(row["maps"])
    for stage, count in [("online", 192), ("panel", 48)]:
        p = OUT / (stage + ".json")
        assert digest(p) == receipt[stage]
        gate = load(p)
        assert gate["lock"] == LOCK and len(gate["files"]) == 2 * count
        assert prev.isdisjoint(gate["maps"])
        prev.update(gate["maps"])
        assert all(digest(OUT / k) == h for k, h in gate["files"].items())
    for name, binding in [
        ("history", c.RECEIPT),
        ("paired", digest(OUT / "receipt.json")),
    ]:
        summary = load(OUT / (name + "-summary.json"))
        p = OUT / (name + "-rows.json")
        assert summary["lock"] == LOCK and summary["rows"] == digest(p)
        assert summary["source"] == READER and summary["binding"] == binding
        rows = load(p)["rows"]
        assert len(rows) == 48
        if name == "history":
            with ProcessPoolExecutor(12) as pool:
                replayed = list(pool.map(audit.historical, range(48)))
            assert v.encode(replayed) == v.encode(rows)
            assert summary["stats"] == audit.archive(rows)
        else:
            assert summary["stats"] == audit.summarize(rows)
            with ProcessPoolExecutor(12) as pool:
                assert list(pool.map(verify, enumerate(rows))) == list(range(48))
            eligible = [r for r in rows if r["t"] is not None and r["t"] <= 3990]
            x = np.array(
                [
                    r["skip"]["windows"]["210"]["brier"]
                    - r["natural"]["windows"]["210"]["brier"]
                    for r in eligible
                ]
            )
            idx = np.random.default_rng(250311).integers(0, len(x), (20000, len(x)))
            lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
            d = summary["stats"]["210-skip"]["brier"]
            for k, z in [("mean", x.mean()), ("lo", lo), ("hi", hi)]:
                close(z, d[k])
        print("OK", name, len(rows))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    check()
    from experiments.mars_v30_skill_costs import compute

    assert compute() == load(OUT / "costs.json")
    print("OK costs")
    from experiments import mars_v30_anchor_audit, mars_v30_water_entry

    assert mars_v30_anchor_audit.compute() == load(OUT / "anchor-audit.json")
    assert mars_v30_water_entry.compute() == load(OUT / "entry.json")
    print("OK call state and water entry")
