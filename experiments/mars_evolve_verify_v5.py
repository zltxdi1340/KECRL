"""Read-only checks of pairing, observed feedback and root-level intervention costs."""

from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from experiments.mars_evolve_analysis_v5 import analyze, read


def verify(base, ck):
    summary, logs = analyze(base, ck)
    assert logs == read(base / "traces.json") and summary == read(base / "summary.json")
    dev = base / "dev"
    ids = read(dev / "ids.json")
    tr = read(dev / "train.json")
    counts = defaultdict(Counter)
    physical = Counter()
    for r, spec in ids.items():
        raw = tr[r]
        for group in (raw["training"], raw["check"], *raw["qual"].values()):
            physical["steps"] += sum(map(lambda x: len(x["actions"]), group))
        panel = read(dev / f"panel-{r}.json")
        for i, block in enumerate(spec["panel"]):
            assert len(block) == 9
            samples = panel[i * 9 : i * 9 + 9]
            for item, cell in zip(block, samples, strict=True):
                assert (
                    item["board"] == block[0]["board"]
                    and item["seed"] == block[0]["seed"]
                )
                physical["steps"] += sum(len(x["actions"]) for x in cell.values())
                if item["mine"]:
                    assert all(
                        x["inventory"][0] == samples[0]["old"]["inventory"][0]
                        for a, x in cell.items()
                        if a != "A" and item["reserve"]
                    )
                for a, x in cell.items():
                    if a != "A" and not x["first"] and x["success"]:
                        craft = next(
                            j for j, inv in enumerate(x["inventory"]) if inv[2]
                        )
                        wood = next(j for j, inv in enumerate(x["inventory"]) if inv[0])
                        assert (
                            x["actions"][craft] == "make_wood_pickaxe"
                            and x["actions"][wood] == "do"
                        )
                        assert x["actions"].index("place_stone") < wood < craft
        rows = read(dev / f"flow-{r}.json")
        for i, row in enumerate(rows):
            physical["steps"] += sum(len(x["actions"]) for x in row.values())
            if i < 96 or not raw["approved"]:
                assert row["B"]["recovery"] == 0
            key = (
                "post" if i >= 96 else "pre",
                row["A"]["success"],
                row["B"]["first_wood"],
            )
            c = counts[key]
            c["n"] += 1
            for b in ("B", "C"):
                c[b] += row[b]["success"]
            for name, history in logs[r].items():
                z = history[i]
                route = ("B", "C")[z["action"] ^ spec["binding"]]
                assert z["route"] == route and z["y"] == row[route]["success"]
                assert z["steps"] == len(row["A"]["actions"]) + len(
                    row[route]["actions"]
                )
                c[name] += z["y"]
        for folder in ("probe", "turn"):
            for cell in read(base / folder / f"{r}.json"):
                for a, x in cell["results"].items():
                    physical["steps"] += len(x["actions"])
                    if a.startswith("skip_M") and x["success"]:
                        assert x["actions"][:3] == ["move_up", "place_stone", "do"]
    for key, c in sorted(counts.items()):
        print(*key, dict(c))
    assert physical["steps"] == sum(
        summary["aggregate"][k]["steps"]
        for k in (
            "training",
            "qualB",
            "qualC",
            "check",
            "panel",
            "flow",
            "probe",
            "turn",
        )
    )
    print(physical)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(*map(Path, sys.argv[1:]))
