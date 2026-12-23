"""Scoring boundary. Validate raw episodes, then expose only observation and chosen feedback."""

import json
from pathlib import Path
from collections import Counter, defaultdict
from experiments.mars_dependency_analysis_v3 import audit
from experiments.mars_blind_selector_v4 import Feedback

MODES = ("B_shared", "C_shared", "variable")
ROOTS = tuple(map(str, range(3211, 3219)))


def read(p):
    return json.loads(p.read_text())


def validate(src, role):
    ids = read(src / "design.json")
    assert set(ids) == set(ROOTS) and sum(d["binding"] for d in ids.values()) == 4
    seeds = set()
    groups = {}
    for r, root in ids.items():
        for part, items in root["phases"].items():
            assert len(items) == dict(qual=24, learn=96, transfer=72)[part]
            balance = Counter()
            for event in items:
                shape = tuple(event["shape"])
                assert groups.setdefault(shape, part) == part
                h, v = event["axes"]
                assert h["seed"] == v["seed"]
                for offset in range(3):
                    assert h["seed"] + offset not in seeds
                    seeds.add(h["seed"] + offset)
                assert h["board"][0][1] == v["board"][0][0] == 0
                for arr in ["board", "trees"]:
                    assert [[-y, x] for x, y in h[arr]] == v[arr]
                balance[
                    (shape, event["mask"], event["world"], event["variable_axis"])
                ] += 1
            if part != "qual":
                assert len(balance) == len(items) and set(balance.values()) == {1}
    assert Counter(groups.values()) == dict(qual=3, learn=4, transfer=3)
    data = defaultdict(dict)
    for w in range(3):
        for x in read(src / f"{role}-{w}.json"):
            r, i = x["r"], x["i"]
            spec = ids[r]["phases"][role][i]
            assert spec["world"] == w and i not in data[r]
            assert len(x["twins"]) == 2
            truth = x["truth"]
            assert (role == "qual" and truth is None) or (
                role != "qual" and truth == [[0, 0], [1, 1], [0, 1]][w]
            )
            for axis, runs in enumerate(x["twins"]):
                assert (
                    set(runs) == set("ABC")
                    and len({run["frame"] for run in runs.values()}) == 1
                )
                shared = "B" if ids[r]["binding"] == axis else "C"
                for k, row in runs.items():
                    actual = "A" if k == "A" else "B" if k == shared else "C"
                    audit(spec["axes"][axis], actual, row)
                    if truth and row["y"] is not None:
                        assert row["y"] == truth[int(k != "A")]
            data[r][i] = x
    for r in ROOTS:
        assert sorted(data[r]) == list(range(len(ids[r]["phases"][role])))
    return ids, data


def qualification(src):
    _, data = validate(src, "qual")
    q = {}
    for r, records in data.items():
        for axis in range(2):
            for name in "ABC":
                trials = [x["twins"][axis][name] for x in records.values()]
                hits = sum(x["y"] is not None for x in trials)
                q[r, axis, name] = (hits, sum(len(x["actions"]) for x in trials))
    return q


def axes(root, mode):
    if mode == "variable":
        return (0, 1)
    return (root["binding"] ^ int(mode == "C_shared"),)


def orientation(root, mode, role, i):
    return (
        root["phases"][role][i]["variable_axis"]
        if mode == "variable"
        else axes(root, mode)[0]
    )


class Stream:
    def __init__(self, root, mode, role, records):
        self.events = []
        for i in range(len(records)):
            axis = orientation(root, mode, role, i)
            sand = root["phases"][role][i]["axes"][axis]["board"][0]
            visible = int(sand[0] == 0)
            assert visible == axis
            self.events.append((visible, records[i]["twins"][axis]))
        self.index = 0

    def observe(self):
        axis, runs = self.events[self.index]
        return axis, runs["A"]["y"]

    def advance(self, option):
        if option not in ("B", "C", None):
            raise ValueError(option)
        self.index += 1
        if option is None:
            return None
        row = self.events[self.index - 1][1][option]
        return Feedback(row["y"] is not None, len(row["actions"]))
