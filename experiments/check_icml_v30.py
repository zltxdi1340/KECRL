"""Read-only check of released traces. Brier scores recomputed from observations."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import json
import sys
import numpy as np

from experiments import icml_v30 as trial
from experiments import icml_v30_dev as dev
from experiments import icml_v30_forks as forks
from src.algorithms.mars_open_v17 import DELTAS
from src.knowledge.mars_return_v18 import CHANNELS

LOCK = "10fa894a071120998f1e7214973c4d672dd110d920472ef044ccd4f2d21e7891"


def close(x, y):
    assert abs(x - y) < 1e-12, (x, y)


def reconstruct(ds, panel):
    n = Counter()
    hits = Counter()
    costs = Counter()
    seen = set()
    curve = [0.25]
    step = 0
    for j, l in enumerate(ds):
        o = l["initial"]
        assert l["offset"] == step and l["j"] == j
        for record in l["records"]:
            for e in record["events"]:
                step += 1
                costs[record["d"]["kind"]] += 1
                a = e["request"]
                new = e["after"]
                if a == "do" or a.startswith("move_"):
                    verb = "do" if a == "do" else "move"
                    dr = o["facing"] if a == "do" else a[5:]
                    xx, yy = DELTAS[dr]
                    z = o["near"][dr]
                    pos = (j, o["pos"][0] + xx, o["pos"][1] + yy, z, verb)
                    if z not in ("occupied", "edge") and pos not in seen:
                        if a == "do":
                            vals = {
                                k: new["inventory"][k] > o["inventory"][k]
                                for k in CHANNELS
                                if o["inventory"][k] < 9
                            }
                        else:
                            vals = {"reach": new["pos"] != o["pos"] and not new["dead"]}
                        if vals:
                            seen.add(pos)
                        for f, value in vals.items():
                            key = (verb, z, f)
                            hits[key] += int(value)
                            n[key] += 1
                o = new
                if step % 1050 == 0:
                    errors = []
                    for p in panel:
                        key = (p["kind"], p["tile"], p["field"])
                        errors.append(((1 + hits[key]) / (2 + n[key]) - p["y"]) ** 2)
                    curve.append(mean(errors))
        assert step == l["offset"] + l["steps"]
    assert step == sum(costs.values()) == 4200 and len(curve) == 5
    out = dict(zip(("initial", "early", "mid", "late", "end"), curve))
    return dict(**out, auc=(sum(curve) - (curve[0] + curve[-1]) / 2) / 4, **costs)


def dev_one(i):
    panel = dev.read(i, "panel")
    trial.panel_checks(panel, i + 64)
    table = dev.load(dev.OUT / "rows.json")["rows"][i]
    for m in dev.MODES:
        ds = dev.read(i, m)
        raw = reconstruct(ds, panel)
        for k, v in raw.items():
            close(v, table[m]["metrics"][k])
        if m.startswith("quota"):
            assert raw["probe"] == 48
    base = dev.read(i, "u")
    for k, a in forks.anchors(base).items():
        anchor = forks.prefix(base, a["t"])
        for m in (*forks.FORKS, "delay"):
            ds = dev.read(i, k + "-" + m)
            assert forks.prefix(ds, a["t"]) == anchor
            step = sum(l["steps"] for l in ds)
            assert step >= a["t"] + 420
            dev.validate(ds, {}, step)
            if m in ("defer", "delay"):
                first = next(r["d"] for t, _, _, r in forks.records(ds) if t == a["t"])
                if m == "defer":
                    reference = first
                else:
                    assert reference == first
    return i


def formal_one(i):
    panel = trial.read("panel", i, "held")
    trial.panel_checks(panel, i)
    row = trial.load(trial.OUT / "rows.json")["rows"][i]
    assert set(row) == set(trial.ARMS)
    raw = {}
    for arm in trial.ARMS:
        ds = trial.read("online", i, arm)
        metrics = reconstruct(ds, panel)
        for key, v in metrics.items():
            close(row[arm][key], v)
        raw[arm] = metrics["auc"]
    return raw


def check_stats(rows):
    summary = trial.load(trial.OUT / "summary.json")
    names = {
        "probe_only": "practice",
        "practice_only": "probe",
        "probe_base": "library",
    }
    arms = [x for x in trial.ARMS if x != "v30"]
    assert len(arms) == 14
    x = np.array([[r[m] - r["v30"] for m in arms] for r in rows])
    idx = np.random.default_rng(250311).integers(0, len(rows), size=(20000, len(rows)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5], axis=0)
    signs = (
        np.random.default_rng(250310).integers(
            0, 2, size=(100000, len(rows)), dtype=np.int8
        )
        * 2
        - 1
    )
    p = (1 + np.count_nonzero(signs @ x >= x.sum(axis=0) - 1e-12, axis=0)) / 100001
    running = 0.0
    for rank, j in enumerate(np.argsort(p)):
        running = min(1.0, max(running, (14 - rank) * p[j]))
        d = summary["tests"][names.get(arms[j], arms[j])]
        for f, v in dict(
            mean=x[:, j].mean(), lo=lo[j], hi=hi[j], p=p[j], holm=running
        ).items():
            close(d[f], v)
        assert d["passed"] == bool(
            running < 0.05 and lo[j] > 0 and x[:, j].mean() >= 0.005
        )
    for arm in trial.ARMS:
        close(summary["means"][arm]["auc"], mean(r[arm] for r in rows))
    assert summary["overall"] == all(
        summary["tests"][m]["passed"] for m in trial.CONTROLS
    )


def main(role):
    assert trial.confirm() == LOCK
    assert trial.dev_receipt() == trial.load(trial.OUT / "development.json")
    if role == "dev":
        with ProcessPoolExecutor(4) as pool:
            assert list(pool.map(dev_one, range(dev.N))) == list(range(dev.N))
        print("OK development", dev.N, "roots", "96 online, 240 forks, 24 panels")
        return
    assert role == "formal"
    rec = trial.load(trial.OUT / "receipt.json")
    assert rec["steps"] == 3027840
    assert rec["files"] == {
        str(p.relative_to(trial.OUT)): trial.digest(p)
        for p in trial.OUT.rglob("*")
        if p.is_file() and p.name != "receipt.json"
    }
    known = trial.exclusions()
    for r in trial.load(trial.OUT / "pilot.json")["rows"]:
        known.update(r["maps"])
    for stage, n in (("online", 720), ("panel", 48)):
        gate = trial.load(trial.OUT / (stage + ".json"))
        assert gate["lock"] == LOCK and len(gate["files"]) == n
        assert all(trial.digest(Path(p)) == h for p, h in gate["files"].items())
        assert known.isdisjoint(gate["maps"])
        known.update(gate["maps"])
    with ProcessPoolExecutor(16) as pool:
        rows = list(pool.map(formal_one, range(trial.N)))
    check_stats(rows)
    print("OK formal", trial.N, "roots, 720 online, 48 panels, 14 paired tests")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main(sys.argv[1])
