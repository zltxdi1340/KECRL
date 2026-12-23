"""Offline scoring on held-forward lives. Labels never enter the controller."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import json, sys
from statistics import mean
from experiments.mars_growth_v21 import (
    Learner,
    Memory,
    more,
    seeds,
    ARMS,
    ROOTS,
    LIVES,
    LIMIT,
)
from experiments.audit_mars_return_v18 import paired


def check_trial(trial):
    times = [trial["born"]] + [x[0] for x in trial["checks"]]
    assert times == sorted(set(times)) and len(times) <= 3
    assert bool(trial["module"]) == (
        len(times) == 3 and all(y for _, y in trial["checks"])
    )


class Prior:
    """A simple age + location baseline fit to previous public observations only."""

    def __init__(self):
        self.n = Counter()
        self.loss = Counter()

    def predict(self, cell, h):
        rate = (self.loss[h, None] + 1) / (self.n[None] + 2)
        return (self.loss[h, cell] + 20 * rate) / (self.n[cell] + 20)

    def add(self, old):
        for cell, before, after in old:
            self.n[None] += 1
            self.n[cell] += 1
            for k, (x, y) in enumerate(zip(before, after)):
                if y < x:
                    self.loss[k, None] += 1
                    self.loss[k, cell] += 1


def audit(data, m, prior, key):
    i, j, a = data["i"], data["j"], data["arm"]
    assert tuple(data["seeds"]) == seeds(i, j)
    assert m.digest() == data["begin"] and m.terminal_index == data["hypothesis"]
    agent = Learner(m, j, seeds(i, j)[2], data["actions"], a != "no_risk")
    o = data["initial"]
    assert not o["terminal"] and not o["busy"] and o["pos"] == [0, 0]
    label = key["channels"]
    h = label.index("health")
    f = label.index("food")
    w = label.index("drink")
    h0 = m.terminal_index
    frozen = deepcopy(m)
    c = Counter()
    c["id_correct"] = int(h0 == h)
    c["id_missing"] = int(h0 is None)
    c["id_wrong"] = int(h0 is not None and h0 != h)
    assert not agent.visits and not agent.local
    agent.start(o)
    seen = {tuple(o["pos"])}
    t = 0
    predictions = []
    old = []
    for r in data["records"]:
        d = r["d"]
        events = r["events"]
        assert not o["terminal"] and not o["busy"] and events
        assert agent.choose(o) == d
        c[d["mode"]] += 1
        cell = (t // 40, o["pos"][0] // 8, o["pos"][1] // 8)
        old.append((cell, o["values"], events[0]["values"]))
        if h0 is not None:
            p = prior.predict(cell, h0)
            danger = max(frozen.risk(tile) for tile in o["adjacent"])
            y = int(events[0]["values"][h] < o["values"][h])
            predictions.append(((p - y) ** 2, (min(1.0, p + danger) - y) ** 2))
        start = o
        for q, after in enumerate(events):
            assert not o["terminal"] and t < LIMIT
            assert set(after) == {
                "pos",
                "adjacent",
                "here",
                "values",
                "busy",
                "terminal",
                "facing",
            }
            assert len(after["values"]) == len(label) and len(after["adjacent"]) == 4
            t += 1
            if q + 1 < len(events):
                assert more(start, d, events[: q + 1])
            elif t < LIMIT and not after["terminal"]:
                assert not more(start, d, events)
            c["forced"] += o["busy"]
            c["alive"] += int(not after["terminal"])
            c["stocked"] += int(
                not after["terminal"]
                and min(after["values"][f], after["values"][w]) > 0
            )
            seen.add(tuple(after["pos"]))
            for k in (f, w, label.index("energy")):
                if after["values"][k] > o["values"][k]:
                    c[label[k] + "_events"] += 1
            o = after
        if d["mode"] in ("check", "reuse"):
            s = m.fx.live[d["token"], d["k"]]
            assert s["born"] < j and all(n < j for n, _ in s["checks"])
            assert s["action"] == d["a"] and s["span"] == d["span"]
            assert bool(s["module"]) == (d["mode"] == "reuse")
            assert start["values"][d["k"]] < data["initial"]["values"][d["k"]]
            actual = -1 if events[0]["busy"] else start["adjacent"][start["facing"]]
            ok = (
                not o["terminal"]
                and not o["busy"]
                and o["pos"] == start["pos"]
                and o["facing"] == start["facing"]
                and actual == d["token"]
                and o["values"][d["k"]] > start["values"][d["k"]]
            )
            assert r["result"]["ok"] == ok
            if ok:
                name = label[d["k"]]
                c[name + "_" + d["mode"]] += 1
                action = key["actions"][d["a"]]
                if name == "drink":
                    assert action == "do" and actual == key["tiles"]["water"]
                elif name == "energy":
                    assert action == "sleep" and actual == -1
                elif name == "food":
                    assert action == "do" and actual in (
                        key["tiles"]["cow"],
                        key["tiles"]["ripe-plant"],
                    )
        assert agent.learn(start, d, events) == r["result"]
    assert m.digest() == data["end"] and m.terminal_index == data["terminal_guess"]
    assert t == data["steps"] and (t == LIMIT or o["terminal"])
    for s in m.fx.history:
        check_trial(s)
        if s["module"]:
            c[label[s["k"]] + "_modules"] += 1
    prior.add(old)
    c.update(
        visited=len(seen),
        steps=t,
        censored=int(not o["terminal"]),
        wall=data["wall"],
        modules=len(m.fx.library.modules),
        spi=len(m.fx.history),
    )
    if predictions:
        c["brier_base"] = mean(p for p, _ in predictions)
        c["brier_local"] = mean(p for _, p in predictions)
        c["brier_diff"] = c["brier_base"] - c["brier_local"]
    return dict(c)


def root_rows(root, i):
    key = json.loads((root / "replay" / str(i) / "key.json").read_text())
    memories = {a: Memory() for a in ARMS}
    priors = {a: Prior() for a in ARMS}
    rows = {a: [] for a in ARMS}
    maps = set()
    for j in range(LIVES):
        group = []
        for a in ARMS:
            data = json.loads(
                (root / "run" / str(i) / f"{j}-{a}" / "trace.json").read_text()
            )
            assert (data["i"], data["j"], data["arm"]) == (i, j, a)
            group.append(data)
            if a == "reset":
                memories[a] = Memory()
                priors[a] = Prior()
            rows[a].append(audit(data, memories[a], priors[a], key))
        for g in group[1:]:
            assert (
                g["map_sha"] == group[0]["map_sha"]
                and g["initial"] == group[0]["initial"]
            )
            if j == 0:
                assert g["records"] == group[0]["records"]
        maps.add(group[0]["map_sha"])
    assert len(maps) == LIVES
    with (root / "replay" / str(i) / "audit.json").open("x") as f:
        json.dump(
            dict(
                rows=rows,
                maps=sorted(maps),
                history={a: m.fx.history for a, m in memories.items()},
            ),
            f,
            allow_nan=False,
        )
    print("AUDIT", i, flush=True)


def windows(lives):
    early, mid, late = (mean(r["alive"] for r in lives[j : j + 4]) for j in (0, 4, 8))
    out = dict(early=early, mid=mid, late=late, growth=late - early)
    for k in (
        "stocked",
        "visited",
        "avoid",
        "food_events",
        "drink_events",
        "energy_events",
        "forced",
    ):
        out[k] = mean(r.get(k, 0) for r in lives[8:])
    return out


def summarize(root):
    rows = {a: [] for a in ARMS}
    maps = set()
    for i in range(ROOTS):
        data = json.loads((root / "replay" / str(i) / "audit.json").read_text())
        assert maps.isdisjoint(data["maps"])
        maps.update(data["maps"])
        for a in ARMS:
            rows[a].append(data["rows"][a])
    assert len(maps) == ROOTS * LIVES
    summaries = {a: [windows(seq) for seq in v] for a, v in rows.items()}
    ctrl = summaries["continual"]
    comp = {
        a: {k: paired(ctrl, v, k) for k in ctrl[0]}
        for a, v in summaries.items()
        if a != "continual"
    }
    for a, rs in rows.items():
        print(a, {k: round(mean(r[k] for r in summaries[a]), 3) for k in ctrl[0]})
        print(
            "alive", *[round(mean(s[j]["alive"] for s in rs), 1) for j in range(LIVES)]
        )
        print("totals", dict(sum((Counter(r) for seq in rs for r in seq), Counter())))
        print(
            "roots",
            {
                k: sum(any(r.get(k) for r in seq) for seq in rs)
                for k in (
                    "drink_modules",
                    "drink_reuse",
                    "energy_modules",
                    "energy_reuse",
                    "food_modules",
                    "food_reuse",
                    "food_events",
                )
            },
        )
        print(
            "brier",
            [
                (k, mean(v) if v else None)
                for k in ("brier_base", "brier_local")
                if (
                    v := [
                        mean(r[k] for r in seq if k in r)
                        for seq in rs
                        if any(k in r for r in seq)
                    ]
                )
            ],
        )
    print(
        {a: {k: r[k] for k in ("late", "growth", "stocked")} for a, r in comp.items()}
    )
    with (root / "summary.json").open("x") as f:
        json.dump(
            dict(rows=rows, summaries=summaries, contrasts=comp),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    assert __debug__
    if len(sys.argv) > 2:
        root_rows(Path(sys.argv[1]), int(sys.argv[2]))
    else:
        summarize(Path(sys.argv[1]))
