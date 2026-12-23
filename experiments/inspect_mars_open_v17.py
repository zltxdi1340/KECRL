"""Post hoc decision sensitivity on the exact multi-arm prefixes, without acting."""

from collections import Counter
from copy import deepcopy
import json, sys
from pathlib import Path
from experiments.mars_open_v17 import Explorer, LIMIT, ROOTS


def inspect(root):
    total = Counter()
    for i in range(ROOTS):
        data = json.loads((root / str(i) / "multi/life.json").read_text())
        agent = Explorer(data["agent_seed"], "multi")
        obs = data["initial"]
        first = set()
        for row in data["records"]:
            t = row["t"]
            d = row["decision"]
            if (
                d["kind"] == "practice"
                and d["tile"] == "water"
                and d["family"] not in first
            ):
                family = d["family"]
                first.add(family)
                for variant in ("one", "current_only"):
                    other = deepcopy(agent)
                    if variant == "one":
                        other.arm = "one"
                    else:
                        # Remove past site memory for this material only. All
                        # currently visible cells are re-observed by decide().
                        other.seen[d["tile"]].clear()
                    alt = other.decide(obs, LIMIT - t)
                    same = all(alt.get(k) == d[k] for k in ("kind", "tile", "family"))
                    total[family, variant, "same" if same else "different"] += 1
                    if i == 9:
                        print(
                            i,
                            t,
                            family,
                            d["gap"],
                            d["n"],
                            variant,
                            alt["kind"],
                            alt.get("tile"),
                            alt.get("family"),
                        )
            assert d == agent.decide(obs, LIMIT - t)
            assert row["outcome"] == agent.update(d, row["events"])
            obs = row["events"][-1]["after"]
    print(total)


if __name__ == "__main__":
    inspect(Path(sys.argv[1]))
