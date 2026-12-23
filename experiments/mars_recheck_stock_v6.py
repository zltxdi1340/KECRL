"""Inventory coverage, empirical consumption, and paid reassessment controls."""

from collections import Counter, defaultdict
from itertools import combinations
import json, sys
from pathlib import Path
from experiments.mars_evolve_analysis_v5 import read


def stock(row):
    return (row["stocks"][row["prefix"] - 1] if row["prefix"] else row["start"])[:2]


def coverage(history, arrivals):
    successes = [r for r in history if r["success"]]
    observed = {tuple(stock(r)) for r in successes}
    match = all(tuple(pair) in observed for pair in arrivals)
    costs = []
    for r in successes:
        before = stock(r)
        after = r["stocks"][r["prefix"]][:2]
        costs.append([a - b for a, b in zip(before, after)])
    # Conservative on all successful qualification outputs. No access to task ID.
    enough = bool(costs) and all(
        all(v >= d for v, d in zip(pair, c)) for pair in arrivals for c in costs
    )
    return match, enough


def decide(name, eligible, covered, enough, probes):
    if not eligible or name == "old":
        return False, 0
    if name == "coverage":
        return covered, 0
    if name == "consume":
        return enough, 0
    if name == "switch" or (name == "target" and covered):
        return True, 0
    assert name in ("uniform", "all", "target")
    n = 2 if name == "uniform" else 4
    selected = probes[:n]
    assert len(selected) == n
    return (
        any(r["success"] for r in selected)
        and not any(stock(r)[0] and not r["success"] for r in selected),
        n,
    )


def validate(r, task, count):
    assert len(r["actions"]) == len(r["stocks"]) <= 9 and r["start"][1] == count
    j = r["prefix"]
    suffix = r["actions"][j:]
    assert bool(stock(r)[0]) == bool(suffix)
    if suffix:
        assert suffix[0] == ("make_wood_pickaxe", "make_stone_pickaxe")[task]
    assert r["success"] == bool(
        suffix
        and len(suffix) == 3
        and suffix[-1] == "do"
        and r["stocks"][-1][task + 4] == 1
        and r["stocks"][-1][task + 2] == 1
    )


def score(cell, use, n):
    branch = "new" if use else "old"
    final = [pair[branch] for pair in cell["final"]]
    return dict(
        new=int(use),
        wins=sum(r["success"] for r in final),
        steps=sum(len(r["actions"]) for r in final),
        probes=n,
        probe_steps=sum(len(r["actions"]) for r in cell["probes"][:n]),
    )


NAMES = ("old", "switch", "coverage", "consume", "target", "all", "uniform")


def analyze(base):
    tr = read(base / "dev/train.json")
    totals = defaultdict(Counter)
    physical = Counter()
    logs = {}
    seen = set()
    for k, d in tr.items():
        raw = read(base / "resource" / f"{k}.json")
        quals = [d["check"], raw["qualification"]]
        assert [len(z) for z in quals] == [32, 32]
        physical["extra_qual"] += sum(len(r["actions"]) for r in quals[1])
        cells = raw["cells"]
        assert len(cells) == 4
        decisions = []
        for i, cell in enumerate(cells):
            task, n = i // 2, i % 2
            for role, count in [
                ("given", 4),
                ("history", 8),
                ("probes", 4),
                ("final", 24),
            ]:
                assert len(cell[role]) == count
                for row in cell[role]:
                    recs = list(row.values()) if role == "final" else [row]
                    assert len({(r["seed"], r["initial"]) for r in recs}) == 1
                    seed = recs[0]["seed"]
                    assert seed not in seen
                    seen.add(seed)
                    for r in recs:
                        validate(r, task, n + 1)
                        physical[role] += len(r["actions"])
            ok = [r["inventory"][-1][:2] for r in quals[n] if r["inventory"][-1][0]]
            eligible = len(ok) >= 16
            physical[f"gate{n+1}"] += int(eligible and task == 0)
            historic = [
                r
                for other in cells[2 * task : 2 * task + 2]
                for key in ("given", "history")
                for r in other[key]
            ]
            covered, enough = coverage(historic, ok)
            decisions.append(
                dict(
                    eligible=eligible, covered=covered, enough=enough, qual_hits=len(ok)
                )
            )
        logs[k] = dict(evidence=decisions)
        for name in NAMES:
            log = []
            for i, (cell, z) in enumerate(zip(cells, decisions)):
                use, n = decide(
                    name, z["eligible"], z["covered"], z["enough"], cell["probes"]
                )
                result = score(cell, use, n)
                log.append(result)
                totals[name].update(result)
                totals[name][f"win{i}"] += result["wins"]
            logs[k][name] = log
        active = [i for i, z in enumerate(decisions) if z["eligible"]]
        checks = sum(r["probes"] for r in logs[k]["target"]) // 4
        sets = list(combinations(active, checks))
        for pick in sets:
            for i in range(4):
                row = logs[k]["all" if i in pick else "switch"][i]
                for metric, val in row.items():
                    totals["random"][metric] += val / len(sets)
                totals["random"][f"win{i}"] += row["wins"] / len(sets)
    return dict(totals=totals, physical=physical, logs=logs)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = analyze(Path(sys.argv[1]))
    file = Path(sys.argv[2])
    if file.exists():
        assert read(file) == result
    else:
        with file.open("x") as f:
            json.dump(result, f, sort_keys=True)
