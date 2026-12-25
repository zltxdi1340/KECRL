"""Trace attribution and paired root diagnostics. No policy or simulator calls."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import sys
from experiments import mars_v30_causal as c
from experiments.mars_v30_causal import v, OUT, records, load, digest, publish
from experiments.stats_mars_icml_v25 import contrast
from experiments.stats_mars_transfer_v26 import score
from src.algorithms.mars_open_v17 import DELTAS


def check(x, y):
    assert abs(x - y) < 1e-10, (x, y)


def keys(panel):
    k = defaultdict(list)
    for p in panel:
        k[p["kind"], p["tile"], p["field"]].append(p["y"])
    assert len(k) == 20 and all(len(x) == 4 for x in k.values())
    return k


def trace(ds, panel):
    labels = keys(panel)
    events = [e for l in ds for e in l["evidence"]]
    n, h = Counter(), Counter()
    out = Counter()
    by_time = defaultdict(list)
    first = {}
    for t, a, z, f, y, src, site in events:
        k = a, z, f
        if k not in labels:
            continue
        q = "/".join(k)
        prior = (1 + h[k]) / (2 + n[k])
        h[k] += y
        n[k] += 1
        posterior = (1 + h[k]) / (2 + n[k])
        gain = mean((prior - u) ** 2 - (posterior - u) ** 2 for u in labels[k]) / 20
        w = (7 - 2 * ((t - 1) // 1050)) / 8
        new = n[k] == 1
        if new:
            first[q] = t
            out["first_" + src] += 1
        out["n_" + src] += 1
        out["first" if new else "repeat"] += gain * w
        out["credit_" + src] += gain * w
        by_time[t].append((site, q, new, gain, src))
    met = score(events, panel, [])
    check(0.25 - out["first"] - out["repeat"], met["auc"])
    check(0.25 - sum(x[3] for rows in by_time.values() for x in rows), met["end"])
    return dict(**met, **out), first, by_time


def points(j, o):
    x, y = o["pos"]
    return {(j, x + dx, y + dy) for dx, dy in DELTAS.values()} | {(j, x, y)}


def materials(o):
    return ({o["here"]} | set(o["near"].values())) - {"edge", "occupied"}


def follow(ds, by_time):
    visible, ever, visited = set(), set(), set()
    calls = []
    active = None
    for l in ds:
        j = l["j"]
        o = l["initial"]
        visible.update(points(j, o))
        ever.update(materials(o))
        visited.add((j, *o["pos"]))
        active = None
        t = l["offset"]
        for r in l["records"]:
            d = r["d"]
            direct = d["kind"] == "reuse"
            if direct:
                active = dict(
                    t=t,
                    j=j,
                    spi=d["family"] + "/" + d["tile"],
                    ok=r["result"]["success"],
                    dst=d["dst"],
                    new_dest=bool(
                        r["result"]["success"] and tuple(d["dst"]) not in visited
                    ),
                    paid=len(r["events"]),
                    after=0,
                    sites=[],
                    materials=[],
                    later_materials=[],
                    updates=0,
                    first=[],
                    immediate=0,
                    immediate_first=[],
                    site_updates=0,
                    site_first=[],
                    later_positions=0,
                    gain=0.0,
                    site_gain=0.0,
                )
                calls.append(active)
            for e in r["events"]:
                t += 1
                o = e["after"]
                p = (j, *o["pos"])
                pts = points(j, o)
                zs = materials(o)
                if active is not None:
                    if direct:
                        active["sites"].extend(sorted(pts - visible))
                        active["materials"].extend(sorted(zs - ever))
                    else:
                        active["later_positions"] += int(p not in visited)
                        active["later_materials"].extend(sorted(zs - ever))
                        active["after"] += 1
                    for site, q, new, gain, src in by_time.get(t, ()):
                        if direct:
                            assert src == "reuse"
                            active["immediate"] += 1
                            if new:
                                active["immediate_first"].append(q)
                        else:
                            active["updates"] += 1
                            active["gain"] += gain
                            if new:
                                active["first"].append([t, q, src])
                            if tuple(site) in active["sites"]:
                                active["site_updates"] += 1
                                active["site_gain"] += gain
                                if new:
                                    active["site_first"].append([t, q, src])
                    if active["after"] == 50:
                        active = None
                visible.update(pts)
                ever.update(zs)
                visited.add(p)
        assert t == l["steps"] + l["offset"]
    return calls


def totals(calls):
    out = {"calls": len(calls)}
    for k in (
        "ok",
        "new_dest",
        "paid",
        "after",
        "updates",
        "immediate",
        "site_updates",
        "later_positions",
        "gain",
        "site_gain",
    ):
        out[k] = sum(x[k] for x in calls)
    for k in (
        "sites",
        "materials",
        "later_materials",
        "first",
        "site_first",
        "immediate_first",
    ):
        out[k] = sum(len(x[k]) for x in calls)
    for k in (
        "sites",
        "first",
        "site_first",
        "after",
        "updates",
        "site_updates",
        "later_positions",
        "materials",
        "later_materials",
    ):
        out["any_" + k] = sum(bool(x[k]) for x in calls)
    return out


def historical(i):
    p = v.read("panel", i, "held")
    v.panel_checks(p, i)
    rows = v.load(v.OUT / "rows.json")["rows"][i]
    row = {}
    for m in (
        "v30",
        "probe_base",
        "full",
        "count_base",
        "probe_only",
        "count_joint",
        "count_random",
    ):
        ds = v.read("online", i, m)
        met, first, bt = trace(ds, p)
        check(met["auc"], rows[m]["auc"])
        row[m] = dict(metrics=met, first=first)
        if m == "v30":
            calls = follow(ds, bt)
            assert (
                len(calls) == rows[m]["calls"]
                and sum(x["paid"] for x in calls) == rows[m]["reuse"]
            )
            row[m]["calls"] = calls
    return row


def coverage(rows, a, b):
    table = Counter()
    by = defaultdict(Counter)
    for r in rows:
        for q in set(r[a]["first"]) | set(r[b]["first"]):
            cat = (
                "both"
                if q in r[a]["first"] and q in r[b]["first"]
                else a if q in r[a]["first"] else b
            )
            table[cat] += 1
            by[q][cat] += 1
    table["neither"] = 20 * len(rows) - sum(table.values())
    return dict(totals=table, questions=by)


def archive(rows):
    allcalls = [x for r in rows for x in r["v30"]["calls"]]
    calls = {
        k: totals([x for x in allcalls if x["spi"] == k])
        for k in sorted({x["spi"] for x in allcalls})
    }
    calls["all"] = totals(allcalls)
    modes = {}
    for m in rows[0]:
        agg = [r[m]["metrics"] for r in rows]
        modes[m] = {
            k: mean(r.get(k, 0) for r in agg)
            for k in sorted({k for r in agg for k in r})
        }
    return dict(
        arms=modes,
        calls=calls,
        roots_with_calls=sum(bool(r["v30"]["calls"]) for r in rows),
        roots_with_first=sum(any(x["first"] for x in r["v30"]["calls"]) for r in rows),
        coverage=coverage(rows, "v30", "probe_base"),
    )


def window(ds, bt, t, h):
    new = set()
    sites = set()
    count = 0
    loss = 0.25
    for s, evs in bt.items():
        if s > t + h:
            continue
        for _, q, first, g, _ in evs:
            loss -= g
            if s > t:
                if first:
                    new.add(q)
                count += 1
    assert 0 <= t < t + h <= 4200
    for l in ds:
        j = l["j"]
        sites.add((j, *l["initial"]["pos"]))
        s = l["offset"]
        for r in l["records"]:
            for e in r["events"]:
                if s == t:
                    before = len(sites)
                sites.add((j, *e["after"]["pos"]))
                s += 1
                if s == t + h:
                    return dict(
                        brier=loss,
                        questions=len(new),
                        updates=count,
                        positions=len(sites) - before,
                        which=sorted(new),
                    )
    raise ValueError("window incomplete")


def diagnose(i):
    p = c.read(i, "panel")
    c.panel_checks(p, i)
    ds = {m: c.read(i, m) for m in c.ARMS}
    t = c.anchor(ds["natural"])
    out = {}
    for m, lives in ds.items():
        met, _ = c.validate(lives, i, m)
        if m in ("skip", "off"):
            assert c.prefix(lives, t) == c.prefix(ds["natural"], t)
        a, first, bt = trace(lives, p)
        out[m] = dict(metrics={**met, **a, "covered": len(first)}, first=first)
        if m != "base" and t is not None:
            out[m]["windows"] = {
                str(h): window(lives, bt, t, h) for h in (50, 210, 420) if t + h <= 4200
            }
            out[m]["action"] = next(
                r["d"]["kind"] for s, _, _, r in records(lives) if s == t
            )
        if m == "natural":
            out[m]["calls"] = follow(lives, bt)
    if t is not None:
        assert out["skip"]["action"] == out["off"]["action"] != "reuse"
        assert out["natural"]["action"] == "reuse"
    out["t"] = t
    return out


def paired(rows, a, b, k, lower=False, h=None):
    def val(r, m):
        return r[m]["metrics"][k] if h is None else r[m]["windows"][str(h)][k]

    x = [(val(r, a) - val(r, b)) * (-1 if lower else 1) for r in rows]
    return dict(
        n=len(rows),
        treatment=mean(val(r, a) for r in rows),
        control=mean(val(r, b) for r in rows),
        **contrast(x),
    )


def summarize(rows):
    result = {}
    for a, b in [
        ("natural", "skip"),
        ("natural", "off"),
        ("off", "base"),
        ("natural", "base"),
    ]:
        result[a + "-" + b] = {
            k: paired(rows, a, b, k, k in ("auc", "end"))
            for k in (
                "auc",
                "end",
                "covered",
                "visited",
                "development",
                "reuse",
                "probe",
                "deaths",
            )
        }
    for k in ("auc", "end", "covered"):
        check(
            result["natural-off"][k]["mean"] + result["off-base"][k]["mean"],
            result["natural-base"][k]["mean"],
        )
    for h in (50, 210, 420):
        arr = [r for r in rows if r["t"] is not None and r["t"] + h <= 4200]
        if not arr:
            continue
        for m in ("skip", "off"):
            result[str(h) + "-" + m] = {
                k: paired(arr, "natural", m, k, k == "brier", h)
                for k in ("brier", "questions", "positions", "updates")
            }
    anchors = [r["t"] for r in rows if r["t"] is not None]
    result["anchor"] = dict(
        n=len(anchors),
        times=anchors,
        alternative=Counter(r["skip"]["action"] for r in rows if r["t"] is not None),
    )
    result["overlap"] = coverage(rows, "natural", "base")
    result["calls"] = totals([x for r in rows for x in r["natural"]["calls"]])
    return result


def main(stage):
    lock = c.confirm()
    if stage == "history":
        assert (
            digest(v.OUT / "rows.json")
            == load(v.OUT / "receipt.json")["files"]["rows.json"]
        )
        fn, n = historical, v.N
        binding = c.RECEIPT
    else:
        assert stage == "paired"
        receipt = load(OUT / "receipt.json")
        assert receipt["lock"] == lock
        for k in ("online", "panel"):
            file = OUT / (k + ".json")
            assert receipt[k] == digest(file)
            assert all(
                digest(OUT / name) == h for name, h in load(file)["files"].items()
            )
        fn, n = diagnose, c.N
        binding = digest(OUT / "receipt.json")
    with ProcessPoolExecutor(8) as pool:
        rows = list(pool.map(fn, range(n)))
    assert c.confirm() == lock
    stats = archive(rows) if stage == "history" else summarize(rows)
    publish(OUT / (stage + "-rows.json"), dict(rows=rows))
    publish(
        OUT / (stage + "-summary.json"),
        dict(
            source=digest(Path(__file__)),
            lock=lock,
            binding=binding,
            rows=digest(OUT / (stage + "-rows.json")),
            stats=stats,
        ),
    )
    print("ok", stage, n)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main(sys.argv[1])
