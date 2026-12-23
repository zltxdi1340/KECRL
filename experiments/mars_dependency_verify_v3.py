"""Recount contrasts, posterior support and route choices without the planner or Mars."""

from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
import json
import sys


def read(path):
    return json.loads(path.read_text())


def check(folder):
    src = folder / "dev"
    stats = read(folder / "summary.json")
    ids = read(src / "ids.json")
    logs = read(folder / "traces.json")
    records = {}
    ledger = Counter()
    calibration = Counter()
    setup = Counter()
    for w in range(3):
        for phase in ["prepare", "test"]:
            for row in read(src / f"{phase}-{w}.json"):
                r, i, role = row["root"], row["i"], row["role"]
                assert (r, role, i) not in records
                records[r, role, i] = row
                for k, x in row["runs"].items():
                    n = len(x["actions"])
                    ledger[role] += n
                    if k in "ABC":
                        setup[r, role] += n
                if role == "test":
                    ledger["truth"] += 2
                if role == "cal":
                    key = row["runs"]["A"]["y"] is None
                    for k in "BC":
                        x = row["runs"][k]
                        if x["actions"]:
                            calibration[r, key, k, "n"] += 1
                            calibration[r, key, k, "hits"] += int(x["y"] is not None)
                            calibration[r, key, k, "length"] += len(x["actions"])
    assert dict(ledger) == stats["ledger"]
    roots = stats["roots"]["history/0.005"]
    assert logs["history"] == logs["switch"]
    detail = Counter()
    for r in ids:
        score = steps = 0
        for i in range(96):
            item = ids[r]["test"][i]
            row = records[r, "test", i]
            branches = row["runs"]
            a = branches["A"]["y"]
            z = a is None
            k = (
                None
                if a == 1
                else (
                    "B"
                    if not z
                    else "C" if branches["C"]["reason"] != "unavailable" else None
                )
            )
            choices = [(0, None)]
            for j in "BC":
                if j == "C" and not branches["C"]["actions"]:
                    continue
                n = calibration[r, z, j, "n"]
                hits = calibration[r, z, j, "hits"]
                cost = (
                    calibration[r, z, j, "length"] / n
                    if j == "B"
                    else len(branches[j]["actions"])
                )
                gain = {None: 1 / 18, 1: 0, 0: 0.25}[a] * (hits + 1) / (
                    n + 2
                ) - cost / 200
                choices.append((gain, j))
            assert max(choices, key=lambda t: t[0])[1] == k
            b = branches[k]["y"] if k else None
            posterior = [
                v
                for v in [(0, 0), (0, 1), (1, 1)]
                if a in (None, v[0]) and b in (None, v[1])
            ]
            p = int((0, 1) in posterior) / len(posterior)
            trace = next(x for x in logs["history"] if x[:2] == [r, i])
            assert trace[3:] == [k, b, p]
            steps += (
                2
                + len(branches["A"]["actions"])
                + (len(branches[k]["actions"]) if k else 0)
            )
            score += (p - int(row["truth"] == [0, 1])) ** 2
            if a is None:
                detail["A_miss"] += 1
                detail["B_rescue"] += int(branches["B"]["y"] is not None)
                detail["C_rescue"] += int(branches["C"]["y"] is not None)
                detail["C_resolved"] += int(branches["C"]["y"] == 0)
            if item["z"] == 0:
                other = records[r, "test", i + 1]
                assert other["truth"] == row["truth"]
                for j in "ABC":
                    detail["front_change_" + j] += int(
                        other["runs"][j]["y"] is not None
                    ) - int(branches[j]["y"] is not None)
        assert isclose(roots[r]["brier"], score / 96) and roots[r]["stream"] == steps
        assert isclose(
            roots[r]["gross"],
            (score + (steps + setup[r, "qual"] + setup[r, "cal"]) / 200) / 96,
        )
    cross = read(folder / "swap" / "paired.json")
    assert len({(x["root"], x["i"]) for x in cross}) == 192
    for x in cross:
        before = records[x["root"], "test", x["i"]]["runs"]
        assert x["i"] % 4 == 0 and x["runs"]["C"] == before["C"]
        for k in "AB":
            detail["swap_gain_" + k] += int(x["runs"][k]["y"] is not None) - int(
                before[k]["y"] is not None
            )
    print(sum(ledger.values()), dict(detail))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    check(Path(sys.argv[1]))
