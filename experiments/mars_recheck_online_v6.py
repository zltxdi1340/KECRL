"""Stronger fallback controls and prefix accounting, fixed native trajectories."""

from collections import Counter
from pathlib import Path
import json, random, sys
from experiments.mars_recheck_infer_v6 import refine, allowed, identify
from experiments.mars_evolve_analysis_v5 import read

NAMES = ("unconditional", "memo", "online", "pretest")


def replay(raw, name, ordering=None):
    bank = raw["probes"]
    models = [refine(set(range(4)), 3, b[4]["craft"]) for b in bank]
    if name == "pretest":
        models = [{h} for h in identify(bank, False)]
    ruled_out = set()
    c = Counter(steps=10 if name == "pretest" else 2)
    curve = []
    for idx in ordering if ordering is not None else range(128):
        row = raw["rows"][idx]
        t, m = row["task"], row["mask"]
        attempt = (t, m) not in ruled_out and any(allowed(h, m) for h in models[t])
        r = row["records"]["rescue" if attempt else "old"]
        if r["craft"] is not None:
            if name == "memo" and not r["craft"]:
                ruled_out.add((t, r["location"]))
            if name == "online":
                models[t] = refine(models[t], r["location"], r["craft"])
        c["steps"] += len(r["actions"])
        c["wins"] += int(r["success"])
        c["refused"] += int(r["craft"] is False)
        if r["actions"][:2] == ["do", "move_up"]:
            c["retries"] += 1
        curve.append(c["steps"])
    return dict(totals=c, curve=curve)


def analyze(folder):
    cases = [read(folder / f"{k}.json") for k in range(5111, 5127)]
    rows = {name: [replay(raw, name) for raw in cases] for name in NAMES}
    aggregate = {}
    for name in NAMES:
        logs = rows[name]
        aggregate[name] = dict(
            totals=sum([z["totals"] for z in logs], Counter()),
            curve=[sum(z["curve"][i] for z in logs) for i in range(7, 128, 8)],
        )
    delta = [
        x["totals"]["steps"] - y["totals"]["steps"]
        for x, y in zip(rows["online"], rows["pretest"])
    ]
    permutations = []
    for seed in range(100):
        savings = 0
        for i, raw in enumerate(cases):
            rng = random.Random(1811000 + seed * 100 + i)
            rounds = list(range(16))
            rng.shuffle(rounds)
            order = []
            for j in rounds:
                indices = list(range(8 * j, 8 * j + 8))
                rng.shuffle(indices)
                order += indices
            z = replay(raw, "online", order)
            savings += z["totals"]["steps"] - rows["pretest"][i]["totals"]["steps"]
            assert z["totals"]["wins"] == rows["pretest"][i]["totals"]["wins"]
        permutations.append(savings)
    return dict(aggregate=aggregate, delta=delta, permutations=permutations)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    obj = analyze(Path(sys.argv[1]))
    file = Path(sys.argv[2])
    if file.exists():
        assert obj == read(file)
    else:
        with file.open("x") as f:
            json.dump(obj, f, sort_keys=True)
