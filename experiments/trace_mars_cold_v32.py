"""Exploratory breakdown of cold development. No training or policy changes."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
from experiments import mars_cold_v32 as c
from experiments.stats_mars_icml_v25 import contrast

ROOT = c.OUT / "open"


def trace(task):
    row, receipt = task
    i, m = row["i"], row["arm"]
    path = ROOT / f"{i}-{m}.gz"
    assert (
        receipt["sha"] == c.digest(path) and i == receipt["i"] and m == receipt["arm"]
    )
    data = json.loads(gzip.decompress(path.read_bytes()))
    hist = {}
    for l in data["lives"]:
        t = l["offset"]
        o = l["initial"]
        for r in l["records"]:
            t += len(r["events"])
            if r["d"]["kind"] == "tech_try":
                hist[t] = (o, r["menu"])
            o = r["events"][-1]["after"]
    paths = {}
    stats = Counter()
    for e in data["skills"]:
        k = e["key"]
        t = e["t"]
        at = [t, e["j"] + 1]
        if e["kind"] == "freeze":
            p = dict(
                key=k,
                origin=e["origin"],
                start=at,
                checks=[],
                version=e["version"],
                rule=e["rule"],
            )
            paths[k, e["version"]] = p
            if e["origin"] == "tech_try":
                o, menu = hist[t]
                prices = {x[0]: x[1:] for x in menu["technology"]}
                shadow = menu["shadow"]
                p.update(
                    n=len(prices),
                    shadow=shadow,
                    prices=prices,
                    held={
                        k: v
                        for k, v in o["inventory"].items()
                        if k in (*c.RESOURCES, *c.TOOLS) and v
                    },
                    near=o["near"],
                )
                if shadow in prices and shadow != k:
                    p["reversal"] = (
                        prices[k][3] > prices[shadow][3]
                        and prices[k][7] < prices[shadow][7]
                    )
            continue
        p = paths[k, e["version"]]
        if e["kind"] == "check":
            p["checks"].append(at + [e["ok"]])
            if e.get("module"):
                p["qualified"] = at
            if not e["ok"]:
                p["rejected"] = True
        elif e["ok"]:
            p.setdefault("reuse", at)
            if at[1] > p["qualified"][1]:
                p.setdefault("later", at)
        else:
            stats["fail_" + k] += 1
    for p in paths.values():
        k = p["key"]
        if k == "manufacture/stone_pickaxe":
            stats[
                "stone_pick_" + ("reject" if "rejected" in p else str(len(p["checks"])))
            ] += 1
        if p["origin"] != "tech_try":
            continue
        stats["started"] += 1
        if "reuse" in p:
            stats["active_use"] += 1
        if p["n"] < 2:
            continue
        stats["multi_start"] += 1
        if "qualified" in p:
            stats["multi_pass"] += 1
        if "reuse" in p:
            stats["chain"] += 1
            if k.startswith("manufacture/"):
                stats["crafted_chain"] += 1
            if p.get("reversal"):
                stats["reverse_chain"] += 1
    assert stats["chain"] == row["metrics"]["chain"]
    for k in (
        "targets",
        "qualified",
        "used",
        "mineral_hits",
        "multi",
        "checks",
        "uses",
    ):
        stats[k] = row["metrics"][k]
    stats["care"] = row["actions"].get("care", 0)
    return dict(i=i, arm=m, stats=dict(stats), paths=list(paths.values()))


def run(write=False):
    assert __debug__
    audit = c.load(ROOT / "audit.json")
    assert audit["gate"] == c.digest(ROOT / "gate.json")
    gate = c.load(ROOT / "gate.json")
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(trace, zip(audit["rows"], gate["rows"], strict=True)))
    totals = {}
    pairs = {}

    def metric(m, key):
        return [r["stats"].get(key, 0) for r in rows if r["arm"] == m]

    for m in c.ARMS:
        totals[m] = dict(
            sum((Counter(r["stats"]) for r in rows if r["arm"] == m), Counter())
        )
        if m != c.ARMS[0]:
            pairs[m] = {
                k: contrast(
                    [
                        a - b
                        for a, b in zip(metric(c.ARMS[0], k), metric(m, k), strict=True)
                    ]
                )
                for k in (
                    "chain",
                    "multi_start",
                    "multi_pass",
                    "crafted_chain",
                    "targets",
                    "qualified",
                    "used",
                    "active_use",
                    "mineral_hits",
                )
            }
            assert pairs[m]["chain"] == audit["paired"][m]
    result = dict(
        audit=c.digest(ROOT / "audit.json"),
        script=c.digest(Path(__file__)),
        rows=rows,
        totals=totals,
        paired=pairs,
    )
    path = ROOT / "exploratory.json"
    if write:
        c.publish(path, result)
    assert c.load(path) == result
    print("OK exploratory", len(rows))


if __name__ == "__main__":
    run(sys.argv[1:] == ["publish"])
