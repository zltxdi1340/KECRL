"""Descriptive decomposition, separate from the pre-run comparisons."""

from collections import Counter
import json, sys
from pathlib import Path
from statistics import mean


def main(root):
    s = json.loads((root / "summary.json").read_text())
    arms = s["rows"]
    ids = [i for i, r in enumerate(arms["multi"]) if r["gate"] is not None]
    for arm, rows in arms.items():
        cost = sum((Counter(r["cost"]) for r in rows), Counter())
        print(
            arm,
            "gates",
            sum(r["gate"] is not None for r in rows),
            "deaths",
            sum(r["dead"] for r in rows),
            "steps",
            sum(r["steps"] for r in rows),
            "wall",
            round(sum(r["wall"] for r in rows), 2),
        )
        print("cost", dict(cost))
        print(
            "curve",
            *[
                round(mean(r["curve"][str(t)] for r in rows), 4)
                for t in (60, 120, 180, 240)
            ],
        )
        print(
            "score contributions",
            *[
                round(mean(sum(r["by"][k] for k in tiles) for r in rows), 4)
                for tiles in [
                    ("tree",),
                    ("water",),
                    ("grass",),
                    ("stone", "iron", "coal", "diamond", "sand", "path", "lava"),
                ]
            ],
        )
        print(
            "supported",
            round(mean(r["supported"] for r in rows), 4),
            "tree/water counts",
            *[sum(len(r["samples"][k]) >= 3 for r in rows) for k in ("tree", "water")],
        )
        if arm in ("multi", "locked") and ids:
            print(
                "gated",
                {
                    k: round(mean(rows[i][k] for i in ids), 4)
                    for k in ("gate", "at_gate", "gain", "after", "new", "first")
                },
            )
            print(
                "wait after gate",
                sum(
                    sum(
                        len(rec["events"])
                        for rec in json.loads(
                            (root / str(i) / arm / "life.json").read_text()
                        )["records"]
                        if rec["t"] >= rows[i]["gate"]
                        and rec["decision"]["kind"] == "wait"
                    )
                    for i in ids
                ),
            )
    for arm, metrics in s["comparisons"].items():
        for name, value in metrics.items():
            if value and (arm in ("locked", "no_prop") or name == "gain"):
                print(arm, name, {k: round(v, 5) for k, v in value.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]))
