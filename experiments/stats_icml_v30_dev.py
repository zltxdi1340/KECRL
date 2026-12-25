"""Offline labels for probe and practice diagnostics."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiments import icml_v30_dev as dev, icml_v30_forks as forks
from experiments.icml_v30_dev import (
    N,
    OUT,
    read,
    load,
    MODES,
    digest,
    publish,
    validate,
    KEY,
)
from experiments.icml_v30_forks import FORKS, STRATA, H, records, prefix
from experiments.stats_mars_transfer_v26 import score
from experiments.stats_mars_icml_v25 import contrast


def events(ds):
    return [x for l in ds for x in l["evidence"]]


def probe(ds, panel):
    ev = events(ds)
    metrics, _ = validate(ds, {}, 4200)
    result = {**score(ev, panel, []), **metrics}
    labels = defaultdict(list)
    for p in panel:
        labels[p["kind"], p["tile"], p["field"]].append(p["y"])
    n, y = Counter(), Counter()
    paid = {}
    c = Counter(
        dict.fromkeys(
            (
                "offers",
                "extra_count",
                "extra_u",
                "top_disjoint",
                "both",
                "both_disjoint",
                "capped",
                "do",
                "scored",
                "attempts",
                "unscored",
                "move_gain",
                "do_gain",
                "questions",
                "low",
                "high",
            ),
            0,
        )
    )
    by = defaultdict(Counter)
    for t, l, o, r in records(ds):
        d = r["d"]
        offers = r["menu"].get("offers")
        if offers:
            outside = r["menu"]["outside"]
            best = []
            for k in [3, 5]:
                weights = [0.32 * x[k] / x[2] for x in offers]
                best.append(
                    (
                        {x[1] for x, w in zip(offers, weights) if w == max(weights)},
                        max(weights) > outside,
                    )
                )
            (a, u), (b, g) = best
            c["offers"] += 1
            c["top_disjoint"] += not a & b
            c["extra_count"] += g and not u
            c["extra_u"] += u and not g
            c["both"] += u and g
            c["both_disjoint"] += u and g and not a & b
        if d["kind"] != "probe":
            continue
        c["attempts"] += 1
        z = d["tile"]
        item = next(x for x in offers if x[0] == d["direction"])
        by[z]["attempt"] += 1
        for j, e in enumerate(r["events"]):
            if e["request"] == "do":
                c["do"] += 1
                if z in KEY:
                    c["capped"] += o["inventory"][KEY[z][0]] >= 9
                else:
                    c["unscored"] += 1
                paid[t + j + 1] = item
            o = e["after"]
    bins = defaultdict(list)
    for t, op, z, f, hit, source, _ in ev:
        key = op, z, f
        p = (y[key] + 1) / (n[key] + 2)
        n[key] += 1
        y[key] += hit
        if key not in labels:
            continue
        p2 = (y[key] + 1) / (n[key] + 2)
        gain = mean((p - v) ** 2 - (p2 - v) ** 2 for v in labels[key]) / 20
        if source == "probe":
            c[op + "_gain"] += gain
            if op == "do":
                c["scored"] += 1
                by[z]["gain"] += gain
                by[z]["n"] += 1
                item = paid[t]
                assert item[1] == z
                bins["first" if n[key] == 1 else "2-4" if n[key] <= 4 else "5+"].append(
                    [item[3], item[5], gain]
                )
    c["questions"] = len(set(n) & set(labels))
    return dict(metrics={**result, **c}, tiles=by, bins=bins)


def branch(ds, panel, a, m):
    t = a["t"]
    assert prefix(ds, t) == a["prefix"]
    ev = events(ds)

    def loss(h):
        return score([x for x in ev if x[0] <= t + h], panel, [])["end"]

    out = dict(
        before=loss(0),
        half=loss(H // 2),
        end=loss(H),
        practice=0,
        check=0,
        reuse=0,
        target=0,
        registered=0,
        target_calls=0,
        probe=0,
        new=0,
    )
    before = {tuple(x[1:4]) for x in ev if x[0] <= t}
    after = {tuple(x[1:4]) for x in ev if t < x[0] <= t + H}
    out["new"] = len(
        (after - before) & {(x["kind"], x["tile"], x["field"]) for x in panel}
    )
    for s, _, _, r in records(ds):
        if not t <= s < t + H:
            continue
        d = r["d"]
        kind = d["kind"]
        match = (d.get("tile"), d.get("family")) == (a["tile"], a["family"])
        if s == t and m in ("now", "alternative"):
            assert (
                kind == "practice"
                and match == (m == "now")
                and d["direction"] == a["direction"]
            )
        if kind in ("practice", "check", "reuse", "probe"):
            out[kind] += min(len(r["events"]), t + H - s)
        if match and s + len(r["events"]) <= t + H:
            out["target"] += kind == "practice"
            out["registered"] += bool(r["result"].get("registered"))
            out["target_calls"] += kind == "reuse"
    if m == "direct":
        assert not out["practice"] + out["check"] + out["reuse"]
    if m == "defer":
        assert not out["target"]
    return out


def root(i):
    panel = read(i, "panel")
    assert len(panel) == 80
    data = {m: probe(read(i, m), panel) for m in MODES}
    for k, anchor in forks.anchors(read(i, "u")).items():
        row = {}
        for m in FORKS:
            name = k + "-" + m
            a = load(OUT / f"{i}-{name}.anchor")
            assert all(a[x] == y for x, y in anchor.items())
            row[m] = branch(read(i, name), panel, a, m)
        assert len({v["before"] for v in row.values()}) == 1
        data[k] = dict(anchor=anchor, results=row)
    return data


def means(rows):
    return {k: mean(r[k] for r in rows) for k in rows[0]}


def summarize(rows):
    out = {}
    for m in MODES:
        arr = [r[m] for r in rows]
        out[m] = means([d["metrics"] for d in arr])
        out[m]["range"] = [fn(d["metrics"]["probe"] for d in arr) for fn in (min, max)]
        out[m]["bins"] = {}
        for b in ("first", "2-4", "5+"):
            vals = [v for d in arr for v in d["bins"].get(b, [])]
            if vals:
                out[m]["bins"][b] = [len(vals), *map(mean, zip(*vals))]
        out[m]["tiles"] = {
            z: sum((d["tiles"].get(z, Counter()) for d in arr), Counter())["attempt"]
            / N
            for z in sorted({k for d in arr for k in d["tiles"]})
        }
    for p in ("", "quota_"):
        out[p + "diff"] = contrast(
            [
                r[p + "u"]["metrics"]["auc"] - r[p + "count"]["metrics"]["auc"]
                for r in rows
            ]
        )
    for k in STRATA:
        a = [r[k] for r in rows if k in r]
        tab = [x["results"] for x in a]

        def diff(m, f):
            return [r[m][f] - r["now"][f] for r in tab]

        gaps = [x["anchor"]["score"] - x["anchor"]["outside"] for x in a]
        out[k] = dict(
            n=len(a),
            gap=mean(gaps),
            by_family=Counter(x["anchor"]["family"] for x in a),
            by_tile=Counter(x["anchor"]["tile"] for x in a),
            correlation=(
                float(np.corrcoef(gaps, diff("defer", "end"))[0, 1])
                if np.std(gaps) * np.std(diff("defer", "end")) > 0
                else None
            ),
            means={m: means([r[m] for r in tab]) for m in FORKS},
            diff={
                m: {f: contrast(diff(m, f)) for f in ("half", "end")} for m in FORKS[1:]
            },
        )
    return out


if __name__ == "__main__":
    assert load(OUT / "design.json")["code"] == digest(Path(dev.__file__))
    assert load(OUT / "branch.json")["code"] == digest(Path(forks.__file__))
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(root, range(N)))
    publish(OUT / "rows.json", dict(code=digest(Path(__file__)), rows=rows))
    publish(OUT / "summary.json", summarize(rows))
