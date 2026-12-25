"""Post-result, read-only mechanism checks. No environment steps, no policy fitting."""

import sys, random, math
from pathlib import Path
from collections import Counter
from tempfile import TemporaryDirectory
from statistics import mean
import numpy as np
from experiments.audit_mars_ab_v23 import traces, load, contrast, panels
from experiments.mars_ab_v23 import seeds, LIMIT, seed_world
from src.environments.mars_blind_v20 import BlindMars
from src.algorithms.mars_ab_v23 import shift, site


def assess(root):
    batch = root / "batch"
    docs = [load(batch / f"audit-{i}.json") for i in range(16)]
    for g, k, ref, keys in [
        ("A", "context", "reset", ["alive", "visited", "stocked"]),
        ("A", "context", "original", ["alive", "visited", "stocked"]),
        ("A", "context", "random_lib", ["alive", "visited", "stocked"]),
        ("B", "kecrl", "reuse", ["visited", "deaths", "stocked", "autonomous_auc"]),
        ("B", "kecrl", "eer", ["visited", "deaths", "stocked", "autonomous_auc"]),
    ]:
        for metric in keys:
            c = contrast([d[g][k][metric] - d[g][ref][metric] for d in docs])
            print(
                g,
                k,
                ref,
                metric,
                *[round(c[x], 6) for x in ("mean", "lo", "hi", "wins", "ties")],
            )
    for a in ("context", "random_lib", "curious_lib", "original"):
        counts = Counter()
        for i in range(16):
            ws, cs, _ = seeds("batch", i, "A", 0)
            seed_world(ws)
            with TemporaryDirectory() as tmp:
                env = BlindMars(Path(tmp) / "codec", ws, cs, LIMIT)
                codec = env._codec
                names = {t: k for k, t in codec._tiles.items()}
            for d in traces(root, "batch", i, "A", a):
                assert d["channels"] == list(codec._channels)
                for r in d["records"]:
                    dec = r["d"]
                    if dec["mode"] != "reuse":
                        continue
                    channel = d["channels"][dec["k"]]
                    key = (
                        channel
                        + "/"
                        + names.get(dec["token"], "cycle")
                        + "/"
                        + codec._actions[dec["a"]]
                    )
                    counts[key] += 1
                    if r["result"]["ok"]:
                        counts[key + "-ok"] += 1
                    if d["j"] >= 75:
                        counts[channel + "-late"] += 1
                        counts[channel + "-late-ok"] += r["result"]["ok"]
        print(a, dict(counts))
    for a in ("kecrl", "reuse", "eer", "information", "budget"):
        c = Counter()
        for i in range(16):
            for d in traces(root, "batch", i, "B", a):
                o = d["initial"]
                visited = {tuple(o["pos"])}
                for r in d["records"]:
                    dec = r["d"]
                    kind = dec["kind"]
                    family = dec.get("family")
                    start = o
                    for e in r["events"]:
                        if kind == "probe" and e["request"] == "do":
                            sid = site(d["j"], shift(tuple(o["pos"]), o["facing"]))
                            c["probes"] += 1
                            c["different_site"] += int(list(sid) != dec["dst"])
                            c["different_material"] += int(
                                o["near"][o["facing"]] != dec["tile"]
                            )
                        o = e["after"]
                        if kind == "reuse":
                            c[family + "_steps"] += 1
                            c[family + "_new_cell"] += int(
                                tuple(o["pos"]) not in visited
                            )
                        visited.add(tuple(o["pos"]))
                    if kind == "reuse":
                        c[family + "_calls"] += 1
                        c[family + "_ok"] += int(r["result"]["success"])
                        c[family + "_stationary"] += int(o["pos"] == start["pos"])
                c["lives"] += 1
        print(a, dict(c))
    for k in ("context", "original", "random_lib", "curious_lib"):
        print(
            "A2",
            k,
            {
                a: round(mean(x["A"][k]["a2"]["local"][a] for x in docs), 5)
                for a in docs[0]["A"][k]["a2"]["local"]
            },
        )
    counts = Counter()
    for i in range(16):
        for d in panels(root, "batch", i, "A"):
            counts[d["condition"] + "/" + d["op"]] += d["y"]
    print("risk events out of 64", dict(counts))


if __name__ == "__main__":
    assess(Path(sys.argv[1]))
