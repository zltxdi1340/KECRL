"""Cross-check selected receipts and independent step accounting across all v6 roles."""

from collections import Counter
from pathlib import Path
import sys
from experiments.mars_evolve_analysis_v5 import read


def verify(base):
    ids = read(base / "dev/ids.json")
    tr = read(base / "dev/train.json")
    traces = read(base / "traces.json")
    report = read(base / "summary.json")
    stock = read(base / "stock.json")
    control = read(base / "conditions.json")
    online = read(base / "online.json")
    paid = read(base / "paid/summary.json")
    steps = Counter()
    seeds = set()
    potential = 0

    def unique(seed):
        assert seed not in seeds
        seeds.add(seed)

    def count(k, records):
        steps[k] += sum(len(x["actions"]) for x in records)

    for j, (k, spec) in enumerate(ids.items()):
        for role in ("train", "check", "flow", "qual"):
            for item in spec[role]:
                unique(item["seed"])
        rows = read(base / f"dev/flow-{k}.json")
        for group in [tr[k]["training"], tr[k]["check"], *tr[k]["qual"].values()]:
            count("primary", group)
        for i, (item, cell) in enumerate(zip(spec["flow"], rows, strict=True)):
            count("primary", cell.values())
            if i >= 72 and not item["given"]:
                for updated, other in (("B", "C"), ("C", "B")):
                    a = cell[updated + ("_trained" if tr[k]["approved"] else "_old")]
                    potential += int(a["success"] or cell[other + "_one"]["success"])
            for name, h in traces[k].items():
                phase, trained, method = name.split("/")
                a, forced, hit, cost = h[i]
                route = "B" if a == spec["bit"] else "C"
                active = phase == "release" and i >= 72 and tr[k]["approved"]
                key = route + "_one"
                if not item["given"] and route == trained:
                    key = route + ("_trained" if active else "_old")
                assert len(cell[key]["actions"]) == cost and cell[key]["success"] == hit
                if forced:
                    assert method in ("select", "untimed", "reset") and key.endswith(
                        "_trained"
                    )
        x = read(base / f"resource/{k}.json")
        count("stock", x["qualification"])
        for i in range(32):
            unique(950000000 + 100000 * j + i)
        for index, cell in enumerate(x["cells"]):
            for role in ("given", "history", "probes"):
                count("stock", cell[role])
                for rec in cell[role]:
                    unique(rec["seed"])
            for pair in cell["final"]:
                count("stock", pair.values())
                unique(pair["old"]["seed"])
            for mode in (
                "all",
                "target",
                "consume",
                "uniform",
                "switch",
                "old",
                "coverage",
            ):
                entry = stock["logs"][k][mode][index]
                chosen = "new" if entry["new"] else "old"
                assert sum(p[chosen]["success"] for p in cell["final"]) == entry["wins"]
                assert (
                    sum(len(p[chosen]["actions"]) for p in cell["final"])
                    == entry["steps"]
                )
        z = read(base / f"facility/{k}.json")
        for t, bank in enumerate(z["probes"]):
            count("facility", bank)
            for i in range(5):
                unique(970000000 + j * 100000 + t * 10 + i)
        for row in z["rows"]:
            unique(row["seed"])
            count("facility", row["records"].values())
            assert len(set(x["initial"] for x in row["records"].values())) == 1
        for v in read(base / f"paid/{k}.json"):
            unique(v["seed"])
            count("paid", [v["rec"]])
    p = report["physical"]
    assert steps["primary"] == sum(
        p[k] for k in ("native_steps", "training", "qual", "check")
    )
    assert steps["stock"] == sum(
        stock["physical"][k]
        for k in ("extra_qual", "final", "given", "history", "probes")
    )
    assert steps["facility"] == sum(control["physical"].values())
    assert potential >= max(
        v["dry"] for n, v in report["totals"].items() if n.startswith("release/")
    )
    assert steps["paid"] == paid["totals"]["probe_steps"]
    for key, arm in (("online", "online"), ("paid", "pretest")):
        baseline = online["aggregate"][arm]["totals"]
        if paid["totals"]["resolved"] == 64 or key == "online":
            assert paid["totals"][key + "_steps"] == baseline["steps"] - (
                32 if key == "online" else 160
            )
            assert paid["totals"][key + "_wins"] == baseline["wins"]
    print(dict(steps), sum(steps.values()), len(seeds), potential)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(Path(sys.argv[1]))
