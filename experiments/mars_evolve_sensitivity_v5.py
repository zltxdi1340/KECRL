"""Post-hoc control for label assignment and exploration using cached trajectories."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys
from experiments.mars_evolve_analysis_v5 import read, scores
from experiments.mars_evolve_choice_v5 import POLICIES, replay


def epsilon_first(rows, binding, seed):
    rng = random.Random(seed)
    winner = {}
    log = []
    for row in rows:
        state = (row["A"]["success"], row["B"]["first_wood"])
        if rng.random() < 0.1 or state not in winner:
            a = rng.randrange(2)
        else:
            a = winner[state]
        arm = ("B", "C")[binding ^ a]
        x = row[arm]
        if x["success"]:
            winner.setdefault(state, a)
        log.append(
            dict(
                route=arm,
                wood=state[1],
                y=int(x["success"]),
                steps=len(row["A"]["actions"]) + len(x["actions"]),
            )
        )
    return log


def main(base):
    totals = defaultdict(Counter)
    for r, roles in read(base / "dev/ids.json").items():
        rows = read(base / "competition" / f"{r}.json")
        for name in (*POLICIES, "eps_first"):
            for swapped in range(2):
                bit = roles["binding"] ^ swapped
                for j in range(100):
                    seed = 830000 + int(r) + 100 * j
                    hist = (
                        epsilon_first(rows, bit, seed)
                        if name == "eps_first"
                        else replay(rows, bit, name, seed)
                    )
                    totals[name].update(scores(hist))
    return {k: {m: v / 200 for m, v in c.items()} for k, c in totals.items()}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1])), sort_keys=True))
