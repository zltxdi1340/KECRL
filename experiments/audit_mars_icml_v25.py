"""Audit online identities, actions and costs before releasing any evaluation jobs."""

import sys
from pathlib import Path
from statistics import mean
from collections import Counter, defaultdict
from hashlib import sha256
from experiments.mars_icml_v25 import (
    traces,
    arms,
    binding,
    GROUPS,
    GRID,
    LIMIT,
    load,
    publish,
    effective,
    aligned,
)
from src.algorithms.mars_value_v24 import ARMS as HISTORICAL, controller
from src.algorithms.mars_ab_v23 import site


def menu_check(row, left):
    d, menu = row["d"], row["menu"]
    hard, keep = menu["hard"], menu["keep"]
    assert 0 < len(d["actions"]) <= left
    assert keep == sorted(set(keep)) and all(0 <= k < len(hard) for k in keep)
    if d["kind"] in ("care", "wait"):
        assert not keep
    else:
        key = [d["kind"], d["direction"], d.get("family"), d["score"]]
        assert key in [hard[i] for i in keep]
    assert row["events"]


def online(root, stage, i):
    bound = binding(root, stage)[1]
    budget = GROUPS[stage][1]
    maps = {}
    out = {}
    for arm in arms(stage):
        total = deaths = 0
        costs, counts = Counter(), Counter()
        practice, checks = defaultdict(set), defaultdict(set)
        qualified = {}
        first, used = {}, {}
        attempted = set()
        prefix = set()
        twin = None
        for x in traces(root, stage, i, arm):
            j = x["j"]
            assert x["offset"] == total and 0 < x["steps"] <= LIMIT
            assert maps.setdefault(str(j), x["map_sha"]) == x["map_sha"]
            if arm in HISTORICAL:
                if not j:
                    twin = controller(x["seeds"][1], arm)
                twin.reset(j)
                twin.rng.seed(x["seeds"][2])
            o = x["initial"]
            if not j:
                prefix.add(tuple(o["pos"]))
            for r in x["records"]:
                d, menu = r["d"], r["menu"]
                before = total
                kind = d["kind"]
                left = min(LIMIT - total + x["offset"], budget - total)
                menu_check(r, left)
                if twin:
                    old = twin.choose(o, left)
                    skip = ("values", "outside", "aborted")
                    assert {k: v for k, v in old.items() if k not in skip} == {
                        k: v for k, v in d.items() if k not in skip
                    }, (arm, i, total, d, old)
                    assert twin.update(o, d, r["events"]) == r["result"]
                counts["decisions"] += 1
                counts["eligible"] += int(any(z[0] == "reuse" for z in menu["hard"]))
                counts["multi_project"] += int(menu.get("projects", 0) >= 2)
                counts["cold"] += int(d.get("cold", False))
                counts["proposed"] += len(menu["hard"])
                counts["kept"] += len(menu["keep"])
                events = r["events"]
                for n, e in enumerate(events):
                    assert not o["dead"]
                    req = "noop" if o["sleeping"] else d["actions"][n]
                    assert req == e["request"] and e["action"] == effective(o, req)
                    if kind == "probe" and req == "do":
                        assert aligned(j, o, d)
                    o = e["after"]
                    total += 1
                    if j == 0 and total <= 100:
                        prefix.add(tuple(o["pos"]))
                costs[kind] += total - before
                if d.get("aborted"):
                    assert kind == "probe" and not aligned(j, o, d) and len(events) == 1
                else:
                    assert len(events) >= len(d["actions"]) or o["dead"]
                if kind in ("practice", "check", "reuse"):
                    pair = d["family"] + "/" + d["tile"]
                    sid = tuple(d["dst"])
                    success = (
                        not o["dead"]
                        and site(j, o["pos"]) == sid
                        and len(events) == len(d["actions"])
                    )
                    assert success == r["result"]["success"] and sid[0] == j
                    assert (pair in qualified) == (kind == "reuse")
                    if kind == "practice":
                        attempted.add(d["family"])
                        first.setdefault(pair, total)
                        assert not checks[pair]
                        practice[pair].add(sid)
                    if kind == "check":
                        assert (
                            practice[pair] and sid not in practice[pair] | checks[pair]
                        )
                        checks[pair].add(sid)
                        if not success:
                            practice[pair].update(checks[pair])
                            checks[pair].clear()
                        if len(checks[pair]) == 2:
                            qualified[pair] = [total, d["program"]]
                    assert bool(r["result"]["registered"]) == (
                        kind == "check" and pair in qualified
                    )
                    if kind == "reuse":
                        assert (
                            qualified[pair][0] <= before
                            and qualified[pair][1] == d["program"]
                        )
                        counts["calls"] += 1
                        if success:
                            used.setdefault(pair, total)
            if twin:
                assert twin.evidence.history == x["evidence"]
                twin.evidence.history = []
            assert x["steps"] == total - x["offset"]
            assert o["dead"] or total == budget or x["steps"] == LIMIT
            deaths += int(o["dead"])
            if j == 0:
                prefix_alive = int(not o["dead"] or total > 100)
        assert total == budget == sum(costs.values())
        if arm in ("reuse", "count_base", "script"):
            assert not first
        if arm in ("no_use", "rate_0"):
            assert not costs["reuse"]
        if arm.startswith("no_"):
            assert arm[3:] not in attempted
        out[arm] = dict(
            steps=total,
            alive=(total - deaths) / (j + 1),
            deaths=deaths,
            costs=dict(costs),
            counts=dict(counts),
            families=sorted(attempted),
            started=first,
            registered=qualified,
            used=used,
            prefix_positions=len(prefix),
            alive100=prefix_alive,
        )
    assert len(set(maps.values())) == len(maps)
    publish(
        root / stage / f"online-{i}.json",
        dict(binding=bound, root=i, maps=maps, rows=out),
    )


def collect(root, stage):
    expected = binding(root, stage)[1]
    maps = set()
    hashes = []
    prior = set()
    for s in list(GROUPS)[: list(GROUPS).index(stage)]:
        prior.update(load(root / s / "online.json")["maps"])
        if (root / s / "panels.json").exists():
            prior.update(load(root / s / "panels.json")["maps"])
    rows = []
    for i in range(GROUPS[stage][0]):
        path = root / stage / f"online-{i}.json"
        doc = load(path)
        assert (
            doc["binding"] == expected
            and doc["root"] == i
            and tuple(doc["rows"]) == arms(stage)
        )
        assert maps.isdisjoint(doc["maps"].values())
        maps.update(doc["maps"].values())
        rows.append(doc["rows"])
        hashes.append(sha256(path.read_bytes()).hexdigest())
    assert maps.isdisjoint(prior)
    publish(
        root / stage / "online.json",
        dict(binding=expected, maps=sorted(maps), hashes=hashes),
    )
    if stage == "cal":
        target = mean(d["joint"]["costs"].get("reuse", 0) for d in rows)
        grid = {
            str(p): mean(d[f"rate_{p}"]["costs"].get("reuse", 0) for d in rows)
            for p in GRID
        }
        selected = min(GRID, key=lambda p: (abs(grid[str(p)] - target), p))
        alive = {a: mean(d[a]["alive"] for d in rows) for a in ("joint", "bare")}
        assert target > 0 and alive["joint"] >= alive["bare"]
        assert all(0 < d["joint"]["costs"]["care"] < GROUPS[stage][1] / 2 for d in rows)
        assert {k.split("/")[0] for d in rows for k in d["joint"]["registered"]} == {
            "contact",
            "propulsion",
        }
        publish(
            root / stage / "gate.json",
            dict(
                rate=selected, grid=grid, target=target, alive=alive, binding=expected
            ),
        )
    print("verified", stage, len(rows), len(maps))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    root, stage = Path(sys.argv[1]), sys.argv[2]
    if sys.argv[3] == "collect":
        collect(root, stage)
    else:
        online(root, stage, int(sys.argv[3]))
