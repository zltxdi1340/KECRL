"""Infer nonconsumed prerequisites from previous interventions or selected feedback."""

from collections import Counter, defaultdict
from pathlib import Path
import json, sys
from experiments.mars_evolve_analysis_v5 import read


def allowed(h, mask):
    return h & mask == h


def refine(hypotheses, mask, outcome):
    if type(outcome) is not bool:
        raise ValueError("invalid intervention")
    result = {h for h in hypotheses if allowed(h, mask) == outcome}
    if not result:
        raise ValueError("no consistent prerequisite")
    return result


def identify(probes, full):
    models = []
    for bank in probes:
        feasible = set(range(4))
        for idx in [4, 0, 1, 2, 3] if full else [4, 1, 2]:
            feasible = refine(feasible, bank[idx]["location"], bank[idx]["craft"])
        if len(feasible) != 1:
            raise ValueError("ambiguous prerequisite")
        models.append(feasible.pop())
    return models


def choose(name, mask, h):
    if name in ("old", "new", "rescue"):
        return name
    if name == "both":
        return "new" if mask == 3 else "old"
    if name == "online":
        return "new" if any(allowed(m, mask) for m in h) else "old"
    if name not in ("select", "full", "direct"):
        raise ValueError(name)
    return ("rescue" if name == "direct" else "new") if allowed(h, mask) else "old"


def check(rec, t, mask, probe):
    acts = rec["actions"]
    assert len(acts) == len(rec["stocks"]) <= 8
    crafts = [
        j
        for j, a in enumerate(acts)
        if a.startswith("make_") and (not j or rec["stocks"][j - 1][0])
    ]
    if rec["craft"] is not None:
        j = crafts[-1]
        assert rec["location"] == (mask if "move_up" in acts[:j] else 3)
        assert rec["craft"] == bool(rec["stocks"][j][2 + t])
    else:
        assert not crafts
    if not probe:
        result = (
            acts[-1] == "do"
            and acts.count("move_up") == 2
            and rec["stocks"][-1][4 + t] == 1
        )
        assert result == rec["success"]


def analyze(folder):
    totals = defaultdict(Counter)
    stats = Counter()
    data = {}
    for j in range(16):
        key = str(5111 + j)
        src = read(folder / f"{key}.json")
        bank = src["probes"]
        assert len(bank) == 2 and len(src["rows"]) == 128
        for t, b in enumerate(bank):
            for i, r in enumerate(b):
                check(r, t, i % 4, True)
                stats["probe_steps"] += len(r["actions"])
        simple, full = identify(bank, False), identify(bank, True)
        assert simple == full
        for i, row in enumerate(src["rows"]):
            assert row["seed"] == 970000000 + 100000 * j + 1000 + i
            for r in row["records"].values():
                check(r, row["task"], row["mask"], False)
                stats["execution_steps"] += len(r["actions"])
        scores = {}
        for name in (
            "old",
            "new",
            "rescue",
            "both",
            "online",
            "select",
            "full",
            "direct",
        ):
            online = [refine(set(range(4)), 3, b[4]["craft"]) for b in bank]
            c = Counter()
            c["setup"] = sum(len(b[4]["actions"]) for b in bank)
            if name in ("select", "full", "direct"):
                c["setup"] += sum(
                    len(b[idx]["actions"])
                    for b in bank
                    for idx in (range(4) if name == "full" else (1, 2))
                )
            for row in src["rows"]:
                t, m = row["task"], row["mask"]
                h = (
                    online[t]
                    if name == "online"
                    else (full if name == "full" else simple)[t]
                )
                action = choose(name, m, h)
                r = row["records"][action]
                if name == "online" and r["craft"] is not None:
                    online[t] = refine(online[t], r["location"], r["craft"])
                c["wins"] += int(r["success"])
                c["steps"] += len(r["actions"])
                c["fail_steps"] += int(not r["success"]) * len(r["actions"])
                c["refused"] += int(r["craft"] is False)
                c[f"cell{t}{m}"] += int(r["success"])
            scores[name] = c
            totals[name].update(c)
        data[key] = dict(models=simple, scores=scores)
    return dict(totals=totals, data=data, physical=stats)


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
