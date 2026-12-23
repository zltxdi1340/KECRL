"""Rebuild headline comparisons using only the native records and fixed v2 protocol."""

import json
from pathlib import Path
from collections import Counter
from statistics import mean
from math import isclose
import sys


def read(p):
    return json.loads(p.read_text())


def verify(folder):
    dev = folder / "dev"
    summary = read(folder / "summary.json")
    training = read(dev / "train.json")
    ids = read(dev / "ids.json")
    worlds = [read(dev / f"world-{w}.json") for w in range(3)]
    records = Counter()
    cost = 0
    for r, roles in ids.items():
        t = training[r]
        q = t["qual"]
        n = lambda rows: sum(len(x["actions"]) for x in rows)
        cost += n(t["probe"]) + n(t["support"]) + sum(n(rows) for rows in q.values())
        spans = {b: sum(x["y"] is not None for x in rows) for b, rows in q.items()}
        assert min(spans[b] for b in ("A", "back", "shortest")) >= 14
        assert max(spans[b] for b in ("local", "full", "switch", "old")) < 14
        for h in (8, 32, 128):
            a_cost = n(q["A"]) + 2 * h
            a_loss = []
            back_loss = []
            deferred = 0
            for i, item in enumerate(roles["test"][:h]):
                case = worlds[item["world"]][r][str(i)]
                branches = case["runs"]
                if h == 128:
                    cost += 2 + n(branches.values())
                    before = branches["old"]["y"] is not None
                    for k in ("local", "full", "back"):
                        after = branches[k]["y"] is not None
                        records[k + "_rescued"] += int(after and not before)
                        records[k + "_lost"] += int(before and not after)
                a = branches["A"]["y"]
                truth = int(case["truth"] == [0, 1])
                p = {None: 1 / 3, 1: 0, 0: 0.5}[a]
                a_cost += len(branches["A"]["actions"])
                a_loss.append((p - truth) ** 2)
                group = [
                    x
                    for x, layout in zip(q["back"], roles["qual"])
                    if layout["group"] == item["group"]
                ]
                chance = (sum(x["y"] is not None for x in group) + 1) / 8
                value = {0: 0.25, 1: 0, None: 1 / 18}[a] * chance
                if value > n(group) / 6 * 0.005:
                    deferred += len(branches["back"]["actions"])
                    b = branches["back"]["y"]
                    if b is not None:
                        p = 0 if b == 0 else (1 if a == 0 else 0.5)
                elif h == 128 and a != 1:
                    records["cost_stop"] += 1
                    records["avoided_steps"] += len(branches["back"]["actions"])
                    assert branches["back"]["y"] is None
                back_loss.append((p - truth) ** 2)
            checks = {
                "A": (a_loss, a_cost),
                "back": (back_loss, a_cost + n(q["back"]) + deferred),
            }
            auto = a_cost + n(t["probe"]) + n(q["old"])
            if h >= 32:
                auto += n(t["support"]) + n(q["local"])
            checks["auto"] = (a_loss, auto)
            for key, (errors, steps) in checks.items():
                run = summary["roots"][f"{h}/0.005/{key}"][r]
                assert steps == run["steps"] and isclose(mean(errors), run["loss"])
                assert isclose((sum(errors) + 0.005 * steps) / h, run["total"])
    assert sum(summary["ledger"].values()) == cost
    paired = read(folder / "audit.json")["paired"]
    for key in ("back", "full", "local"):
        for kind in ("rescued", "lost"):
            assert records[key + "_" + kind] == paired[key][kind]
    print(
        "Checked A, manual return and adaptive costs and losses in 72 root-prefix comparisons."
    )
    print(cost, dict(records))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(Path(sys.argv[1]))
