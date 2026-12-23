"""Join the frozen development audit to the optional post hoc damage observer."""

import json, sys
from pathlib import Path
from collections import Counter
from experiments.mars_life_v19 import ARMS, ROOTS, LIMIT


def main(root):
    assert __debug__
    audit = json.loads((root / "run" / "audit.json").read_text())
    for arm in ARMS:
        rows = audit["rows"][arm]
        assert len(rows) == ROOTS
        s = audit["sums"][arm]
        counts = Counter()
        for i, row in enumerate(rows):
            rec = json.loads(
                (root / "damage" / str(i) / arm / "damage.json").read_text()
            )
            final = rec["terminal"]
            assert (final is None) == bool(row["stats"]["alive"])
            if final:
                assert final["step"] == row["stats"]["steps"] and final["health"] == 0
                counts[final["actor"] + "." + final["operation"]] += 1
                counts["sleeping"] += int(final["sleeping"])
                counts["both_positive"] += int(
                    min(rec["inventory"]["food"], rec["inventory"]["drink"]) > 0
                )
        print(arm, dict(counts))
        print(
            "budget share, coverage (%)",
            round(100 * s["stocked_steps"] / (LIMIT * ROOTS), 3),
            round(100 * s["seen"] / (48 * 48 * ROOTS), 3),
        )
        print(
            "per life",
            {
                k: round(s[k] / ROOTS, 4)
                for k in ("gain", "visited", "stocked_steps", "awake_stocked")
            },
        )
        print(
            "counts",
            {
                k: s.get(k, 0)
                for k in (
                    "alive",
                    "stocked",
                    "food_any",
                    "drink_any",
                    "both_twice",
                    "both_late",
                    "late_and_stocked",
                    "harvest_gain",
                    "hunt_gain",
                    "drink_probe",
                    "drink_active",
                    "energy_gain",
                )
            },
        )
        print(
            "registered / used successfully",
            {
                k: (s.get(k + "_qualified", 0), s.get(k + "_reused", 0))
                for k in ("sow", "drink", "harvest", "rest")
            },
        )
    print(
        "multi minus others", {arm: r["share"] for arm, r in audit["contrasts"].items()}
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
