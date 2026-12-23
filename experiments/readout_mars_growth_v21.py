"""Summarize decisions by evaluator-decoded target and application, not just net gains."""

from collections import Counter
from statistics import mean
from pathlib import Path
import sys, json
from experiments.mars_growth_v21 import ROOTS, LIVES
from experiments.audit_mars_return_v18 import paired


def main(root):
    summary = json.loads((root / "summary.json").read_text())
    counts = Counter()
    labels = Counter()
    for i in range(ROOTS):
        key = json.loads((root / "replay" / str(i) / "key.json").read_text())
        names = {v: k for k, v in key["tiles"].items()}
        for j in range(LIVES):
            data = json.loads(
                (root / "run" / str(i) / f"{j}-continual" / "trace.json").read_text()
            )
            o = data["initial"]
            for row in data["records"]:
                d = row["d"]
                if d["mode"] in ("check", "reuse"):
                    channel = key["channels"][d["k"]]
                    counts[channel, d["mode"]] += 1
                    if row["result"]["ok"]:
                        counts[channel, d["mode"] + "_ok"] += 1
                    if row["result"]["registered"]:
                        labels[
                            channel,
                            names.get(d["token"], "busy"),
                            key["actions"][d["a"]],
                            d["span"],
                        ] += 1
                for e in row["events"]:
                    k = key["channels"].index("food")
                    if e["values"][k] > o["values"][k]:
                        counts["food_source", names[o["adjacent"][o["facing"]]]] += 1
                    o = e
    print("events", counts, "modules", labels)
    seq = summary["rows"]["continual"]
    prior = [dict(b=mean(r["brier_base"] for r in rs[1:])) for rs in seq]
    local = [dict(b=mean(r["brier_local"] for r in rs[1:])) for rs in seq]
    print("Brier reduction", paired(prior, local, "b"))
    for a, rows in summary["rows"].items():
        for j in (0, 4, 8):
            group = [r for rs in rows for r in rs[j : j + 4]]
            print(
                a,
                j + 1,
                {
                    k: sum(r.get(k, 0) for r in group)
                    for k in (
                        "alive",
                        "forced",
                        "drink_reuse",
                        "energy_reuse",
                        "food_reuse",
                        "food_events",
                        "stocked",
                        "visited",
                    )
                },
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
