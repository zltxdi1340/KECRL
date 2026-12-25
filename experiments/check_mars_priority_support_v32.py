"""Count decisions with both tool options before and after discovery, using existing manifests."""

from pathlib import Path
from collections import Counter
from experiments import mars_cold_v32 as c


def report():
    assert __debug__
    base = c.OUT / "open"
    priority = c.load(c.OUT / "priority" / "audit.json")
    assert all(c.digest(Path(k)) == v for k, v in priority["files"].items())
    assert (
        c.digest(base / "exploratory.json")
        == "0c7331da45978d8be8620b56ad5a4c5b43ebb93e1d64b6ad63753c615be410ba"
    )
    paths = c.load(base / "exploratory.json")
    assert paths["audit"] == priority["files"][str(base / "audit.json")]
    counts = {m: Counter() for m in c.ARMS}
    for row, history in zip(priority["rows"], paths["rows"], strict=True):
        assert (row["i"], row["arm"]) == (history["i"], history["arm"])
        first = min(
            (
                p["start"][0]
                for p in history["paths"]
                if p["key"] == "manufacture/wood_pickaxe"
            ),
            default=c.BUDGET + 1,
        )
        stats = counts[row["arm"]]
        stats["roots_with_need"] += int(row["stats"].get("need", 0) > 0)
        for r in row["choices"]:
            if r["pair"] and r["need"]:
                stats["pair_with_need"] += 1
                stats["prior_pick"] += int(r["t"] > first)
                stats["earlier_life_mining_evidence"] += int(
                    any(j < r["j"] for k in r["need"] for j in row["confirmed"][k])
                )
    return counts


if __name__ == "__main__":
    print(report())
