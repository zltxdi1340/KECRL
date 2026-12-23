"""Score only after choices. The privileged comparator is kept outside the learner."""

from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path
import json
import sys

from experiments.mars_blind_selector_v4 import METHODS
from experiments.mars_hidden_learning_v4 import run, restore, interact
from experiments.mars_hidden_records_v4 import (
    validate,
    axes,
    orientation,
    Stream,
    read,
    qualification,
    ROOTS,
    MODES,
)

PRICES = (0.0025, 0.005, 0.01)


def grade(root, records, role, mode, trace, stats=None):
    s = Counter()
    for i, (axis, a, k, valid, steps) in enumerate(trace):
        assert axis == orientation(root, mode, role, i)
        row = records[i]
        runs = row["twins"][axis]
        assert a == runs["A"]["y"]
        confirmed = bool(k and runs[k]["y"] is not None)
        assert (valid is None) == (k is None)
        assert confirmed == bool(valid)
        assert steps == (len(runs[k]["actions"]) if k else 0)
        need = "miss" if a is None else "negative" if a == 0 else "positive"
        s[need] += 1
        s[need + "_hit"] += int(confirmed)
        s["steps"] += len(runs["A"]["actions"]) + steps + 2
        if k:
            s[k] += 1
            s["attempt"] += 1
            s["unavailable"] += int(steps == 0)
            s["valid"] += int(confirmed)
        b = runs[k]["y"] if k else None
        profiles = [
            (u, v)
            for u, v in ((0, 0), (0, 1), (1, 1))
            if a in (None, u) and b in (None, v)
        ]
        assert profiles
        p = int((0, 1) in profiles) / len(profiles)
        s["brier_sum"] += (p - int(row["truth"] == [0, 1])) ** 2
        if stats and a != 1:
            # Scoring only; never passed to the agent.
            for name in ("B", "C"):
                pred = stats.forecast(axis, a is not None, name)[0]
                s["completion_error"] += (pred - int(runs[name]["y"] is not None)) ** 2
    s["brier"] = s["brier_sum"] / len(trace)
    for need in ("miss", "negative"):
        if s[need]:
            s[need + "_rate"] = s[need + "_hit"] / s[need]
    if stats:
        s["prediction"] = s["completion_error"] / (2 * (s["miss"] + s["negative"]))
    return s


def privileged(root, records, role, mode):
    trace = []
    for i in range(len(records)):
        axis = orientation(root, mode, role, i)
        runs = records[i]["twins"][axis]
        shared = "B" if root["binding"] == axis else "C"
        independent = "C" if shared == "B" else "B"
        a = runs["A"]["y"]
        k = independent if a is None else shared if a == 0 else None
        trace.append(
            [
                axis,
                a,
                k,
                runs[k]["y"] is not None if k else None,
                len(runs[k]["actions"]) if k else 0,
            ]
        )
    return trace


def dependency(agent, root, axis):
    b, c = (agent.dependency(axis, k) for k in "BC")
    expected = "B" if root["binding"] == axis else "C"
    guess = "tie" if abs(b - c) < 1e-10 else "B" if b > c else "C"
    return dict(
        B=b,
        C=c,
        truth=expected,
        guess=guess,
        score=0.5 if guess == "tie" else int(expected == guess),
    )


def transfer_agent(method, fitted, root, mode, records, r, price):
    snap = fitted["final"]
    agent = restore(method, snap, 55000 + int(r))
    result = interact(agent, Stream(root, mode, "transfer", records), 72, price)
    assert result["final"] == snap
    return result["trace"], agent


def analyze(src, frozen):
    assert read(frozen) == run(src)
    trained = read(frozen)
    q = qualification(src)
    ids, train = validate(src, "learn")
    _, test = validate(src, "transfer")
    metrics = defaultdict(dict)
    edges = defaultdict(dict)
    traces = {}
    trajectory = defaultdict(list)
    ledger = Counter(qual=sum(cost for n, cost in q.values()))
    for phase, data in [("learn", train), ("transfer", test)]:
        for stream in data.values():
            for row in stream.values():
                ledger[phase] += sum(
                    len(v["actions"]) for runs in row["twins"] for v in runs.values()
                )
                ledger["truth"] += 2
    for r in ROOTS:
        root = ids[r]
        for mode in MODES:
            observed_axes = axes(root, mode)
            frozen_joint = trained[f"{r}/{mode}/joint"]
            for m, checkpoint in enumerate(frozen_joint["checkpoints"], 1):
                model = restore("joint", checkpoint, 0)
                for axis in observed_axes:
                    score = dependency(model, root, axis)
                    trajectory[f"{mode}/{m*12}"].append(score["score"])
                    if m == 8:
                        edges[mode][f"{r}/{axis}"] = score
            for method in (*METHODS, "oracle", "optional"):
                base = "joint" if method == "optional" else method
                if base == "oracle":
                    initial = privileged(root, train[r], "learn", mode)
                else:
                    fitted = trained[f"{r}/{mode}/{base}"]
                    initial = fitted["trace"]
                past = grade(root, train[r], "learn", mode, initial)
                for price in PRICES:
                    if base == "oracle":
                        trace = privileged(root, test[r], "transfer", mode)
                        model = None
                    else:
                        trace, model = transfer_agent(
                            base,
                            fitted,
                            root,
                            mode,
                            test[r],
                            r,
                            price if method == "optional" else None,
                        )
                    if price == 0.005:
                        traces[f"{r}/{mode}/{method}"] = trace
                    future = grade(
                        root,
                        test[r],
                        "transfer",
                        mode,
                        trace,
                        model if base in ("axis", "pool", "outcome", "joint") else None,
                    )
                    arms = (
                        "A"
                        if method == "just_A"
                        else "A" + method[-1] if method.startswith("only_") else "ABC"
                    )
                    qual = sum(
                        q[r, ax, name][1] for ax in observed_axes for name in arms
                    )
                    common = sum(
                        q[r, ax, name][1] for ax in observed_axes for name in "ABC"
                    )
                    total = qual + past["steps"] + future["steps"]
                    result = dict(
                        future,
                        qual=qual,
                        common=common,
                        learn_steps=past["steps"],
                        learn_brier=past["brier"],
                        learn_miss_rate=past["miss_rate"],
                        total=total,
                        operating=future["brier"] + price * future["steps"] / 72,
                        overall=(
                            past["brier_sum"] + future["brier_sum"] + price * total
                        )
                        / 168,
                        common_overall=(
                            past["brier_sum"]
                            + future["brier_sum"]
                            + price * (total + common - qual)
                        )
                        / 168,
                    )
                    metrics[f"{mode}/{method}/{price}"][r] = result
    summary = {
        k: {t: mean(x.get(t, 0) for x in d.values()) for t in set().union(*d.values())}
        for k, d in metrics.items()
    }
    return (
        dict(
            ledger=ledger,
            dependency=edges,
            curve={k: mean(v) for k, v in trajectory.items()},
            summary=summary,
            roots=metrics,
        ),
        traces,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    stats, traces = analyze(*map(Path, sys.argv[1:3]))
    if len(sys.argv) > 3:
        with Path(sys.argv[3]).open("x") as f:
            json.dump(traces, f, sort_keys=True)
    print(json.dumps(stats, indent=2, sort_keys=True))
