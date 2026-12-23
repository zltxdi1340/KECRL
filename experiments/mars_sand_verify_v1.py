"""Independent arithmetic from the fixed 64-instance records for Mars sand v1."""

import json
from collections import Counter
from pathlib import Path
from statistics import mean
import sys


def read(path):
    return json.loads(path.read_text())


def verify(folder):
    dev = folder / "dev1"
    extra = folder / "handoff"
    cases = read(dev / "cases.json")
    summary = read(folder / "summary.json")
    traces = read(folder / "traces.json")
    boards = read(dev / "layouts.json")["stream"]
    assert len(cases) == 512
    assert len(set(c["seed"] for c in cases)) == 512
    assert len({(c["root"], c["index"]) for c in cases}) == 512
    assert all(c["truth"] == c["control"] for c in cases)
    prep = Counter()
    for row in read(dev / "train.json"):
        for role in ("support", "qualification"):
            prep[row["root"], row["arm"]] += sum(len(x["actions"]) for x in row[role])
    assert set(prep.values()) == {192, 456}
    variants = {}
    for tag in ("returnA", "returnB"):
        variant = read(extra / f"{tag}-runs.json")
        qual = read(extra / f"{tag}-qual.json")
        assert len(qual) == 8 and all(
            len(g) == 24 and all(x["reason"] == "valid" for x in g) for g in qual
        )
        assert len(variant) == 512
        variants[tag] = variant
        for c, z in zip(cases, variant):
            a = c["runs"]["B"]["actions"]
            j = a.index(4)
            assert z["seed"] == c["seed"] and z["frame"] == c["runs"]["B"]["frame"]
            assert (
                z["actions"]
                == a[: j + 1]
                + [v ^ 1 for v in reversed(a[:j])]
                + c["runs"]["A"]["actions"]
            )
            assert z["y"] == c["truth"][1] and z["reason"] == "valid"
    assert variants["returnA"] == variants["returnB"]
    geometry = Counter()
    records = Counter()
    for c in cases:
        sand, t, f = boards[c["board"]]
        key = (
            "orthogonal"
            if sum(x * (u + v) for x, u, v in zip(sand, t, f)) == 0
            else "opposite"
        )
        b = c["runs"]["B"]
        geometry[key, b["reason"]] += 1
        assert [0, 1] in [v[:2] for v in b["inventory"]]
        assert b["inventory"][b["actions"].index(4)][:2] == [0, 1]
        assert c["runs"]["A"]["y"] == c["truth"][0]
        if c["truth"][0] == 0:
            records["ambiguous"] += 1
            records["resolved"] += int(b["reason"] == "valid")
            records["probe_steps"] += len(b["actions"])
    extra_steps = records["probe_steps"] + sum(
        v for (r, k), v in prep.items() if k == 1
    )
    for r in range(3211, 3219):
        data = [c for c in cases if c["root"] == r]
        assert len(data) == 64
        raw = traces[f"{r}/64/plan"]
        assert raw == traces[f"{r}/64/screen"]
        steps = 4 * len(data) + prep[r, 1]
        losses = []
        for c, s in zip(data, raw):
            a, b = c["truth"]
            if a:
                assert s["actions"] == ["A"]
                predicted = 0
            else:
                assert s["actions"][-1] == "B"
                steps += len(c["runs"]["B"]["actions"])
                predicted = b if c["runs"]["B"]["reason"] == "valid" else 0.5
            assert s["p"] == predicted
            losses.append((predicted - int(b > a)) ** 2)
        v = summary["roots"]["0.005/64/plan"][r - 3211]
        assert v["root"] == r and v["steps"] == steps and v["brier"] == mean(losses)
        assert abs(v["objective"] - (sum(losses) + 0.005 * steps) / 64) < 1e-12
    print("Geometry:", geometry)
    print("Selected B:", records)
    print(
        "Incremental cost:",
        extra_steps,
        "net per-case loss:",
        (0.005 * extra_steps - 0.25 * records["resolved"]) / 512,
    )
    print(
        "Minimum valid pairs for strict improvement at 7/9 steps:",
        (sum(v for (r, k), v in prep.items() if k == 1) + 9 * records["ambiguous"])
        // 52
        + 1,
    )
    print("Development interactions:", sum(summary["costs"].values()))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    verify(Path(sys.argv[1]))
