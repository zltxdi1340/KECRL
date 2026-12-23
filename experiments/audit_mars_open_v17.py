"""Replay public decisions and independently count physical transitions and gates."""

from collections import Counter, defaultdict
import json, sys
from pathlib import Path
from hashlib import sha256
from src.algorithms.mars_open_v17 import Explorer, ARMS, DELTAS
from experiments.mars_open_v17 import seeds, LIMIT, ROOTS


def audit(data):
    arm = data["arm"]
    assert (data["world_seed"], data["agent_seed"]) == seeds(data["index"])
    assert data["limit"] == LIMIT
    agent = Explorer(data["agent_seed"], arm)
    obs = data["initial"]
    t = 0
    cells = set()
    seen = set()
    blocked = set()
    trained = defaultdict(set)
    checks = defaultdict(set)
    frozen = {}
    registered = set()
    counts = Counter()
    first = {}
    wet = set()

    def note(key, when):
        first.setdefault(key, when)

    def observe(o, when):
        assert set(o) == {"pos", "here", "near", "inventory", "facing", "dead"}
        assert set(o["near"]) == set(DELTAS)
        x, y = o["pos"]
        cells.add((x, y))
        if o["here"] == "water":
            wet.add((x, y))
        for d, (dx, dy) in DELTAS.items():
            if o["near"][d] == "water":
                seen.add((x + dx, y + dy))
                note("saw", when)

    observe(obs, 0)
    for row in data["records"]:
        d = row["decision"]
        kind = d["kind"]
        tile = d.get("tile")
        family = d.get("family")
        dst = tuple(d.get("dst", ()))
        key = (tile, family)
        events = row["events"]
        assert row["t"] == t and not obs["dead"] and events
        assert d == agent.decide(obs, LIMIT - t)
        assert len(events) <= len(d["actions"])
        if kind in ("practice", "check", "reuse"):
            assert tile in blocked
            prog = tuple(d["program"])
            if kind == "practice":
                assert key not in frozen
                trained[key].add(dst)
                if d["n"] > 1:
                    counts["long_plan"] += 1
                if tile == "water":
                    assert d["gap"] == len(seen - cells)
                    note("attempt", t)
                    if family == "propulsion":
                        note("paddle", t)
            else:
                assert frozen[key] == prog
                if kind == "check":
                    assert (
                        key not in registered and dst not in trained[key] | checks[key]
                    )
                    checks[key].add(dst)
                else:
                    assert key in registered
        for j, event in enumerate(events):
            assert not obs["dead"] and event["action"] == d["actions"][j]
            after = event["after"]
            assert sum(abs(a - b) for a, b in zip(obs["pos"], after["pos"])) <= 1
            if obs["pos"] != after["pos"]:
                assert tuple(after["pos"]) == dst
                if after["here"] == "water":
                    assert (
                        tile == "water"
                        and family == "propulsion"
                        and j == len(d["actions"]) - 1
                    )
                    assert set(d["program"]) == {"paddle_a", "paddle_b"}
            t += 1
            counts[kind + "_steps"] += 1
            obs = after
            observe(obs, t)
        complete = len(events) == len(d["actions"])
        assert complete or obs["dead"]
        success = complete and not obs["dead"] and tuple(obs["pos"]) == dst
        assert success == row["outcome"]["success"]
        assert row["outcome"] == agent.update(d, events)
        if kind == "walk" and not success and not obs["dead"]:
            blocked.add(tile)
            if tile == "water":
                note("blocked", t)
        if kind == "practice" and success:
            frozen[key] = prog
            if tile == "water":
                note("learned_entry", t)
        gate = False
        if kind == "check":
            if not success:
                del frozen[key]
                trained[key].update(checks.pop(key))
            elif len(checks[key]) == 2:
                gate = True
                registered.add(key)
                counts["modules"] += 1
                if tile == "water":
                    note("qualified", t)
        assert bool(row["outcome"]["registered"]) == gate
        if kind == "reuse" and tile == "water" and success:
            note("used", t)
            counts["uses"] += 1
            if dst not in trained[key] | checks[key]:
                note("used_elsewhere", t)
    assert t == data["steps"] <= LIMIT and (t == LIMIT or obs["dead"])
    counts.update(steps=t, dead=int(obs["dead"]), cells=len(cells), wet=len(wet))
    return dict(first=first, counts=dict(counts), wall_seconds=data["wall_seconds"])


def main(root):
    assert __debug__
    report = {arm: [] for arm in ARMS}
    hashes = set()
    for i in range(ROOTS):
        maps = set()
        for arm in ARMS:
            path = root / str(i) / arm
            data = json.loads((path / "life.json").read_text())
            assert data["index"] == i and data["arm"] == arm
            assert (
                data["config_sha"]
                == sha256((path / "world.yaml").read_bytes()).hexdigest()
            )
            hashes.add(data["config_sha"])
            maps.add(data["map_sha"])
            report[arm].append(audit(data))
        assert len(maps) == 1
    assert len(hashes) == 1
    for arm, rows in report.items():
        print(
            arm,
            Counter(k for r in rows for k in r["first"]),
            sum((Counter(r["counts"]) for r in rows), Counter()),
            round(sum(r["wall_seconds"] for r in rows), 2),
        )
    with (root / "audit.json").open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
