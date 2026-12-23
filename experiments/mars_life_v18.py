"""Post hoc life and map coverage endpoints on the original paired v18 traces."""

from collections import Counter
from pathlib import Path
import json
from statistics import mean
import sys

from experiments.audit_mars_return_v18 import audit, paired, validate_pair
from experiments.mars_return_v18 import LIMIT, ROOTS, ARMS
from src.algorithms.mars_open_v17 import DELTAS

AREA = 48**2
TIMES = (60, 120, 180, LIMIT)


def add_view(obs, visited, seen, wet, materials):
    x, y = obs["pos"]
    visited.add((x, y))
    seen.add((x, y))
    materials.add(obs["here"])
    if obs["here"] == "water":
        wet.add((x, y))
    for d, (dx, dy) in DELTAS.items():
        tile = obs["near"][d]
        if tile not in ("edge", "occupied"):
            seen.add((x + dx, y + dy))
            materials.add(tile)
    if len(seen) > AREA:
        raise ValueError("map overflow")


def supply(before, event, kind):
    after = event["after"]
    c = Counter()
    if event["action"] == "sleep":
        raise ValueError("unexpected sleep")
    for name in ("drink", "food"):
        new = after["inventory"][name]
        delta = new - before["inventory"][name]
        if delta > 0:
            c[name + "_events"] += 1
            c[name + "_units"] += delta
            c[name + "_" + kind] += 1
            if name == "drink":
                if (
                    event["action"] != "do"
                    or before["near"][before["facing"]] != "water"
                ):
                    raise ValueError("unattributed drink increase")
                c[
                    (
                        "drink_from_water"
                        if before["here"] == "water"
                        else "drink_from_land"
                    )
                ] += 1
        if not new:
            c[name + "_empty"] = 1
    if event["action"] == "do" and before["near"][before["facing"]] == "occupied":
        c["object_do"] = 1
    return c


def measure(data):
    visited, seen, wet, materials = set(), set(), set(), set()
    obs = data["initial"]
    if any(obs["inventory"][k] != 9 for k in ("drink", "food")):
        raise ValueError("initial stores")
    add_view(obs, visited, seen, wet, materials)
    c = Counter()
    t = 0
    for row in data["records"]:
        if t != row["t"]:
            raise ValueError("missing steps")
        kind = row["decision"]["kind"]
        for event in row["events"]:
            if obs["dead"] or t >= LIMIT:
                raise ValueError("episode over")
            t += 1
            c.update(supply(obs, event, kind))
            obs = event["after"]
            add_view(obs, visited, seen, wet, materials)
            inv = obs["inventory"]
            alive = not obs["dead"]
            provisioned = alive and min(inv["food"], inv["drink"]) > 0
            c["provisioned_steps"] += int(provisioned)
            if t in TIMES:
                c[f"alive_{t}"] = int(alive)
                c[f"supplied_{t}"] = int(provisioned)
                c[f"hydrated_{t}"] = int(alive and inv["drink"] > 0)
    if t != data["steps"] or (t < LIMIT and not obs["dead"]):
        raise ValueError("not a complete life")
    for time in TIMES:
        for key in ("alive", "supplied", "hydrated"):
            c.setdefault(f"{key}_{time}", 0)
    for name in ("drink", "food"):
        c[name + "_any"] = int(c[name + "_events"] > 0)
        c[name + "_depleted"] = int(c[name + "_empty"] > 0)
        del c[name + "_empty"]
        c.setdefault(name + "_events", 0)
        c.setdefault(name + "_units", 0)
    for key in (
        "drink_probe",
        "drink_practice",
        "drink_reuse",
        "drink_check",
        "drink_from_land",
        "drink_from_water",
        "object_do",
    ):
        c.setdefault(key, 0)
    c.update(
        steps=t,
        visited=len(visited),
        seen=len(seen),
        wet=len(wet),
        dry=len(visited - wet),
        coverage_pct=100 * len(seen) / AREA,
        terrain_types=len(materials),
        saw_water=int("water" in materials),
        entered_water=int(bool(wet)),
        repeated_drink=int(c["drink_events"] >= 2),
    )
    return dict(c)


def analyze(root):
    summary = json.loads((root / "summary.json").read_text())["rows"]
    rows = {a: [] for a in ARMS}
    maps = set()
    for i in range(ROOTS):
        group = {}
        for arm in ARMS:
            data = json.loads((root / str(i) / arm / "life.json").read_text())
            assert data["index"] == i and data["arm"] == arm
            check = audit(data)
            assert json.loads(json.dumps(check)) == summary[arm][i]
            group[arm] = data
            rows[arm].append(
                dict(measure(data), gain=check["gain"], supported=check["supported"])
            )
        validate_pair(group["multi"], group["locked"])
        assert len({d["map_sha"] for d in group.values()}) == 1
        maps.add(group["multi"]["map_sha"])
    assert len(maps) == ROOTS
    averages = {
        a: {k: mean(x.get(k, 0) for x in rs) for k in sorted(set().union(*rs))}
        for a, rs in rows.items()
    }
    keys = (
        "alive_240",
        "steps",
        "visited",
        "seen",
        "dry",
        "wet",
        "drink_any",
        "drink_events",
        "hydrated_240",
        "provisioned_steps",
    )
    contrasts = {
        a: {k: paired(rows["multi"], rows[a], k) for k in keys}
        for a in ARMS
        if a != "multi"
    }
    return dict(rows=rows, averages=averages, contrasts=contrasts)


def main(root, dest):
    if not __debug__:
        raise RuntimeError("audit requires assertions")
    result = analyze(root)
    with dest.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    for a, r in result["rows"].items():
        print(
            a,
            {
                k: sum(x.get(k, 0) for x in r)
                for k in (
                    "alive_60",
                    "alive_120",
                    "alive_180",
                    "alive_240",
                    "supplied_180",
                    "supplied_240",
                    "hydrated_240",
                    "saw_water",
                    "entered_water",
                    "drink_any",
                    "repeated_drink",
                    "drink_events",
                    "drink_probe",
                    "drink_practice",
                    "drink_from_water",
                    "food_any",
                    "food_depleted",
                    "object_do",
                )
            },
        )
        print(
            {
                k: round(result["averages"][a][k], 3)
                for k in (
                    "steps",
                    "visited",
                    "seen",
                    "coverage_pct",
                    "wet",
                    "dry",
                    "terrain_types",
                    "provisioned_steps",
                )
            }
        )
    print(result["contrasts"]["no_prop"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
