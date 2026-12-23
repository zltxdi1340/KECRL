"""Post-hoc tie sensitivity using only the selected single-removal response per step."""

from functools import lru_cache
from pathlib import Path
from statistics import mean
import sys, json, random
from experiments.mars_adaptive_audit_v9 import (
    read,
    receipt,
    features,
    get_scores,
    prior,
    cost_error,
)

TOL = 1e-12


def replay(entry, validation, permutations=20):
    seed = entry["seed"]
    name = entry["target"]
    history = [
        receipt(r, name, seed + i, features(seed + i))
        for i, r in enumerate(entry["history"], 1)
    ]
    initial = tuple(prior(history))
    labels = [
        receipt(r, name, seed + i, features(seed + i))
        for i, r in enumerate(validation, 100)
    ]
    scan = {p["chosen"]: p["trial"] for p in entry["arms"]["scan"]["path"]}

    @lru_cache(None)
    def scores(hs):
        return get_scores(hs)

    @lru_cache(None)
    def evaluate(hs):
        return cost_error(hs, labels)

    @lru_cache(None)
    def outcome(hs, k):
        y = scan[k]["after_state"][name]
        return tuple(h for h in hs if (k not in h) == y)

    def simulate(order, fixed):
        hs = initial
        choices = []
        h4 = None
        while len(hs) > 1:
            possible = scores(hs)
            priority = scores(initial) if fixed else possible
            value = max(priority[x] for x in possible)
            key = next(x for x in order if x in possible and value - priority[x] <= TOL)
            choices.append(key)
            hs = outcome(hs, key)
            assert hs
            if len(choices) == 4:
                h4 = hs
        return choices, evaluate(h4 or hs)

    def compare(a, b):
        hs = initial
        for idx, (left, right) in enumerate(zip(a, b)):
            if left != right:
                d = scores(hs)
                return dict(
                    index=idx, adaptive=left, fixed=right, gap=d[left] - d[right]
                )
            hs = outcome(hs, left)
        assert a == b
        return None

    paths = {
        arm: [s["chosen"] for s in entry["arms"][arm]["path"]]
        for arm in ("adaptive", "fixed")
    }
    logs = []
    for i in range(permutations + 1):
        order = entry["order"].copy()
        if i:
            random.Random(seed + 10000 + i).shuffle(order)
        a, ya = simulate(order, False)
        b, yb = simulate(order, True)
        logs.append(dict(a=len(a), b=len(b), a4=ya, b4=yb, first=compare(a, b)))
    return dict(primary=compare(paths["adaptive"], paths["fixed"]), reruns=logs)


def run(folder):
    raw = read(folder / "decisions.json")
    labels = read(folder / "responses.json")["cases"]
    results = [replay(r, v) for r, v in zip(raw, labels, strict=True)]
    strict = sum(bool(z["primary"] and z["primary"]["gap"] > TOL) for z in results)
    summary = []
    for group in zip(*(z["reruns"] for z in results), strict=True):
        summary.append(
            dict(
                adaptive=sum(t["a"] for t in group),
                fixed=sum(t["b"] for t in group),
                adaptive4=mean(t["a4"] for t in group),
                fixed4=mean(t["b4"] for t in group),
                strict=sum(bool(t["first"] and t["first"]["gap"] > TOL) for t in group),
            )
        )
    return dict(strict=strict, summary=summary, details=results)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    data = run(Path(sys.argv[1]))
    file = Path(sys.argv[2])
    if file.exists():
        assert read(file) == data
    else:
        with file.open("x") as f:
            json.dump(data, f, sort_keys=True)
    print(data["strict"], data["summary"][0])
    print({k: mean(t[k] for t in data["summary"][1:]) for k in data["summary"][0]})
