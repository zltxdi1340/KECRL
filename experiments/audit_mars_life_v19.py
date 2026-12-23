"""Offline audit for v19: replay decisions and rebuild gates, depletion and coverage."""

from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json, sys
from experiments.audit_mars_return_v18 import KEY, metrics, paired
from experiments.mars_life_v19 import seeds, ROOTS
from src.algorithms.mars_life_v19 import ARMS, Controller, LIMIT, adjacent, shift
from src.skills.mars_life_v19 import FAMILY, TASKS


def drain(clock, asleep, threshold):
    clock += 1 if asleep else 2
    return (0, 1) if clock > 2 * threshold else (clock, 0)


def check_gate(state, d, ok, registered):
    site = tuple(d["dst"])
    kind = d["kind"]
    policy = tuple(d["program"])
    gate = False
    if kind == "practice":
        assert state["policy"] is None and not state["module"]
        state["train"].add(site)
        if ok:
            state["policy"] = policy
    elif kind == "check":
        assert not state["module"] and policy == state["policy"]
        assert site not in state["train"] | state["checks"]
        state["checks"].add(site)
        if not ok:
            state["train"].update(state["checks"])
            state["checks"].clear()
            state["policy"] = None
        elif len(state["checks"]) == 2:
            gate = state["module"] = True
    else:
        assert kind == "reuse" and state["module"] and policy == state["policy"]
    assert gate == bool(registered)


def blank():
    return dict(policy=None, module=False, train=set(), checks=set())


def audit(data):
    arm = data["arm"]
    assert data["version"] == "v19" and data["limit"] == LIMIT
    assert seeds(data["index"]) == (data["world_seed"], data["agent_seed"])
    agent = Controller(data["agent_seed"], arm)
    obs = data["initial"]
    assert not obs["sleeping"] and all(
        obs["inventory"][k] == 9 for k in ("food", "drink", "energy")
    )
    observed = set()
    visited = set()
    wet = set()
    types = set()

    def view(o):
        assert set(o) == {
            "pos",
            "near",
            "here",
            "objects",
            "inventory",
            "sleeping",
            "facing",
            "dead",
        }
        assert set(o["objects"]) == {k for k, v in o["near"].items() if v == "occupied"}
        pos = tuple(o["pos"])
        visited.add(pos)
        observed.add(pos)
        types.add(o["here"])
        if o["here"] == "water":
            wet.add(pos)
        for d, v in o["near"].items():
            if v not in ("occupied", "edge"):
                types.add(v)
                observed.add(shift(pos, d))

    view(obs)
    t = 0
    stats = Counter()
    cost = Counter()
    samples = defaultdict(list)
    gates = defaultdict(blank)
    clocks = Counter()
    drains = Counter()
    depleted = {}
    for row in data["records"]:
        assert t == row["t"] and not obs["dead"] and not obs["sleeping"]
        d = row["decision"]
        events = row["events"]
        assert events and agent.decide(obs, t) == d
        start = obs
        k = d["kind"]
        supply = d.get("family") == FAMILY
        if supply:
            name = d["tile"]
            binding = TASKS[name][0]
            assert arm != "passive"
            assert d["actions"] == d["program"]
            if name == "rest":
                assert d["dst"] == start["pos"] and start["inventory"]["energy"] <= 7
            else:
                assert adjacent(start)[start["facing"]] == binding
                assert tuple(d["dst"]) == shift(start["pos"], start["facing"])
                if name == "sow":
                    assert start["inventory"]["sapling"] > 0
                else:
                    assert start["inventory"][TASKS[name][1]] <= 7
        for j, event in enumerate(events):
            assert not obs["dead"] and t < LIMIT
            if obs["sleeping"]:
                assert supply and d["tile"] == "rest" and event["request"] == "noop"
                assert event["action"] == (
                    "sleep" if obs["inventory"]["energy"] < 9 else "noop"
                )
            else:
                assert event["action"] == event["request"] == d["actions"][j]
            after = event["after"]
            t += 1
            view(after)
            inv = after["inventory"]
            old = obs["inventory"]
            assert sum(abs(a - b) for a, b in zip(obs["pos"], after["pos"])) <= 1
            sleeping = event["action"] == "sleep"
            stats["sleep_steps"] += sleeping
            for field, threshold in (("food", 25), ("drink", 20)):
                clocks[field], loss = drain(clocks[field], sleeping, threshold)
                drains[field] += loss
                if drains[field] >= 9:
                    depleted.setdefault(field, t)
                delta = inv[field] - old[field]
                if delta > 0:
                    assert event["action"] == "do"
                    target = adjacent(obs)[obs["facing"]]
                    if field == "food":
                        assert target in ("cow", "ripe-plant")
                        assert (target == "cow" and k == "hunt") or (
                            target == "ripe-plant" and supply and name == "harvest"
                        )
                        stats["hunt_gain" if target == "cow" else "harvest_gain"] += 1
                    else:
                        assert target == "water"
                    active = supply or k == "hunt"
                    stats[field + "_gain"] += 1
                    source = (
                        "active" if active else ("probe" if k == "probe" else "other")
                    )
                    stats[field + "_" + source] += 1
                    if active and field in depleted:
                        stats[field + "_late"] += 1
                else:
                    assert inv[field] == max(old[field] - loss, 0) or (
                        event["action"] == "do" and inv[field] == 9
                    )
            if inv["energy"] > old["energy"]:
                assert sleeping
                stats["energy_gain"] += 1
            live = not after["dead"]
            stocked = live and min(inv["food"], inv["drink"]) > 0
            stats["stocked_steps"] += stocked
            stats["awake_stocked"] += stocked and not sleeping
            stats["late_stocked"] += stocked and len(depleted) == 2
            stats["damage_steps"] += inv["health"] < old["health"]
            stats["sleep_damage"] += sleeping and inv["health"] < old["health"]
            if live and t in (180, 240, 360, 480, 600):
                stats["alive_" + str(t)] = 1
            cost[("supply_" if supply else "") + k] += 1
            if d.get("goal") in ("drink", "harvest") and k in ("seek", "reuse"):
                stats["routed_steps"] += 1
            obs = after
        assert obs["dead"] or t == LIMIT or not obs["sleeping"]
        assert len(events) >= len(d["actions"]) or obs["dead"]
        assert agent.update(row["t"], start, d, events) == row["outcome"]
        if k == "probe":
            tile = d["tile"]
            channel, truth = KEY[tile]
            old = start["inventory"][channel]
            if old < 9:
                y = int(obs["inventory"][channel] > old)
                assert truth == 0.5 or y == truth
                samples[tile].append((t, y))
        if k in ("practice", "check", "reuse"):
            if supply:
                if name == "sow":
                    ok = (
                        obs["objects"].get(start["facing"]) == "plant"
                        and obs["inventory"]["sapling"]
                        == start["inventory"]["sapling"] - 1
                    )
                else:
                    resource = TASKS[name][1]
                    ok = obs["inventory"][resource] > start["inventory"][resource]
                ok = ok and not obs["dead"] and not obs["sleeping"]
                stats[name + "_" + k] += 1
                if k == "reuse" and ok:
                    stats[name + "_reused"] = 1
                if row["outcome"]["registered"]:
                    stats[name + "_qualified"] = 1
            else:
                ok = (
                    obs["pos"] == d["dst"]
                    and not obs["dead"]
                    and len(events) == len(d["actions"])
                )
                if d["family"] == "propulsion" and row["outcome"]["registered"]:
                    stats["swim_qualified"] = 1
            assert row["outcome"]["success"] == ok
            check_gate(
                gates[d["family"], d["tile"]], d, ok, row["outcome"]["registered"]
            )
    assert t == data["steps"] == sum(cost.values()) and (t == LIMIT or obs["dead"])
    assert agent.evidence.predictions() == data["predictions"]
    for tile, (channel, _) in KEY.items():
        seq = samples[tile]
        assert data["predictions"].get(tile + "/" + channel, 0.5) == (
            1 + sum(y for _, y in seq)
        ) / (2 + len(seq))
    gain, supported, _ = metrics(samples, LIMIT)
    stats.update(
        steps=t,
        alive=int(not obs["dead"]),
        stocked=int(stocked),
        share=stats["stocked_steps"] / LIMIT,
        visited=len(visited),
        seen=len(observed),
        wet=len(wet),
        materials=len(types),
        gain=gain,
        supported=supported,
        modules=sum(g["module"] for g in gates.values()),
        supply_spi=len(agent.supply.trials),
        movement_spi=len(agent.explorer.skills.trials),
        wall=data["wall"],
    )
    for field in ("food", "drink"):
        stats[field + "_any"] = int(stats[field + "_active"] > 0)
        stats[field + "_twice"] = int(stats[field + "_active"] >= 2)
    stats["both_twice"] = int(stats["food_twice"] and stats["drink_twice"])
    stats["both_late"] = int(min(stats["food_late"], stats["drink_late"]) > 0)
    stats["late_and_stocked"] = int(stats["both_late"] and stocked)
    return dict(stats=dict(stats), cost=dict(cost), depleted=depleted)


def main(root):
    assert __debug__
    rows = {a: [] for a in ARMS}
    configs = set()
    maps = set()
    for i in range(ROOTS):
        group = set()
        for a in ARMS:
            folder = root / str(i) / a
            data = json.loads((folder / "life.json").read_text())
            assert data["index"] == i and data["arm"] == a
            assert (
                sha256((folder / "world.yaml").read_bytes()).hexdigest()
                == data["config_sha"]
            )
            group.add(data["map_sha"])
            configs.add(data["config_sha"])
            rows[a].append(audit(data))
        assert len(group) == 1
        maps.update(group)
    assert len(configs) == 1 and len(maps) == ROOTS
    sums = {}
    for a, rs in rows.items():
        sums[a] = {
            k: sum(r["stats"].get(k, 0) for r in rs)
            for k in sorted(set().union(*(r["stats"] for r in rs)))
        }
        print(
            a,
            {
                k: round(sums[a].get(k, 0), 3)
                for k in (
                    "steps",
                    "alive",
                    "stocked",
                    "stocked_steps",
                    "food_any",
                    "drink_any",
                    "both_twice",
                    "both_late",
                    "late_and_stocked",
                    "gain",
                    "visited",
                )
            },
        )
    contrasts = {
        a: {
            k: paired(
                [r["stats"] for r in rows["multi"]], [r["stats"] for r in rows[a]], k
            )
            for k in (
                "share",
                "alive",
                "stocked",
                "both_twice",
                "both_late",
                "gain",
                "seen",
                "awake_stocked",
            )
        }
        for a in ARMS
        if a != "multi"
    }
    with (root / "audit.json").open("x") as f:
        json.dump(
            dict(rows=rows, sums=sums, contrasts=contrasts),
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
