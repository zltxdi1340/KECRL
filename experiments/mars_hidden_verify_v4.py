"""Rebuild chosen-feedback counts, tamper with unchosen outcomes, recount main endpoints."""

from collections import Counter, defaultdict
from pathlib import Path
from math import isclose
import sys

from experiments.mars_hidden_records_v4 import validate, Stream, read, ROOTS, MODES
from experiments.mars_hidden_learning_v4 import Selector, interact, restore


class NotObserved:
    def __getitem__(self, key):
        raise AssertionError("Access to unchosen branch")


def check(folder):
    ids, train = validate(folder / "dev", "learn")
    _, test = validate(folder / "dev", "transfer")
    frozen = read(folder / "frozen.json")
    future = read(folder / "traces.json")
    metrics = read(folder / "summary.json")
    totals = defaultdict(Counter)
    for mode in MODES:
        for r in ROOTS:
            idx = f"{r}/{mode}/joint"
            source = frozen[idx]
            counts = defaultdict(Counter)
            for axis, a, k, ok, n in source["trace"]:
                if k is None:
                    assert a == 1 and ok is None and n == 0
                    continue
                counts[axis, a is not None, k].update(n=1, hits=int(ok), steps=n)
            for axis, contact, k, values in source["final"]["history"]:
                c = counts.pop((axis, contact, k))
                assert values == [c["n"], c["hits"], c["steps"]]
            assert not counts
            for phase, records, trace in [
                ("learn", train, source["trace"]),
                ("transfer", test, future[idx]),
            ]:
                stream = Stream(ids[r], mode, phase, records[r])
                for i, (axis, a, k, ok, n) in enumerate(trace):
                    visible, rec = stream.events[i]
                    assert axis == visible and a == rec["A"]["y"]
                    partial = {"A": {"y": a}, "B": NotObserved(), "C": NotObserved()}
                    if k:
                        partial[k] = {"y": 0 if ok else None, "actions": [None] * n}
                    stream.events[i] = (axis, partial)
                sim = (
                    Selector("joint", 44000 + int(r))
                    if phase == "learn"
                    else restore("joint", source["final"], 55000 + int(r))
                )
                replay = interact(sim, stream, len(trace))
                assert replay["trace"] == trace and replay["final"] == source["final"]
            for name in (
                "joint",
                "previous",
                "reverse",
                "outcome",
                "axis",
                "stay",
                "oracle",
            ):
                active = future[f"{r}/{mode}/{name}"]
                steps = 0
                loss = 0
                for i, (axis, a, k, ok, n) in enumerate(active):
                    setting = ids[r]["phases"]["transfer"][i]
                    assert axis == (
                        {
                            "B_shared": ids[r]["binding"],
                            "C_shared": 1 - ids[r]["binding"],
                            "variable": setting["variable_axis"],
                        }[mode]
                    )
                    raw = test[r][i]["twins"][axis]
                    assert a == raw["A"]["y"]
                    steps += 2 + len(raw["A"]["actions"]) + n
                    if a is None:
                        totals[mode, name]["miss"] += 1
                        totals[mode, name]["rescued"] += int(bool(ok))
                    if k:
                        assert n == len(raw[k]["actions"]) and ok == (
                            raw[k]["y"] is not None
                        )
                    b = raw[k]["y"] if k else None
                    possible = [
                        w
                        for w in ((0, 0), (0, 1), (1, 1))
                        if a in (None, w[0]) and b in (None, w[1])
                    ]
                    p = int((0, 1) in possible) / len(possible)
                    loss += (p - int(test[r][i]["truth"] == [0, 1])) ** 2
                result = metrics["roots"][f"{mode}/{name}/0.005"][r]
                assert steps == result["steps"] and isclose(loss / 72, result["brier"])
    for key, d in totals.items():
        assert isclose(
            d["rescued"] / d["miss"],
            metrics["summary"]["/".join((*key, "0.005"))]["miss_rate"],
        )
        print(*key, d["rescued"], d["miss"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    check(Path(sys.argv[1]))
