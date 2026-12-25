"""Audit paid actions and donor provenance before a separately seeded panel."""

import os, sys, platform
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
from hashlib import sha256
from experiments.mars_transfer_v26 import (
    ROOT,
    GRID,
    MARS,
    CRAFT,
    ARMS,
    STAGES,
    Transfer,
    artifacts,
    base,
    digest,
    load,
    publish,
    life_for,
    seeds,
    seed_world,
    select,
    encode,
    SOURCE,
    LIMIT,
)
from experiments.audit_mars_ab_v23 import (
    Evidence,
    site,
    shift,
    CHANNELS,
    b_score,
    PANELS,
)
from experiments.audit_mars_return_v18 import KEY


def cases(folder, stage, i):
    for rep in range(4):
        for n, tile in enumerate(PANELS["B"]):
            for k, op in enumerate(("move", "do")):
                j = 100 * rep + 2 * n + k
                ws = seeds(stage, i, j)[0]
                seed_world(ws)
                life = life_for(stage == "cpanel", folder / str(j), ws, 1)
                player = life.env._player
                world = life.env._world
                pos = player.pos + player.facing
                _, obj = world[pos]
                if obj is not None:
                    world.remove(obj)
                world[pos] = tile
                player.inventory["drink"] = 6
                if stage == "panel":
                    life.info.update(
                        inventory=player.inventory.copy(), semantic=life.env._sem_view()
                    )
                o = life.observation()
                assert o["near"][o["facing"]] == tile
                z = life.act("do" if op == "do" else "move_" + o["facing"])
                field = KEY[tile][0] if op == "do" else "reach"
                y = (
                    z["inventory"][field] > o["inventory"][field]
                    if op == "do"
                    else z["pos"] != o["pos"] and not z["dead"]
                )
                yield dict(
                    j=j,
                    seed=ws,
                    kind=op,
                    tile=tile,
                    field=field,
                    y=int(y),
                    before=o,
                    after=z,
                    map_sha=life.initial,
                )


def validate(ds, initial, budget=4200):
    imported = {
        x["family"] + "/" + x["tile"]: (0, x["program"]) for x in initial.get("S", [])
    }
    frozen = {}
    ts = ok_import = import_calls = success = 0
    needs = []
    total = 0
    costs = Counter()
    counts = Counter()
    visits = stocked = deaths = 0
    evidence = Evidence()
    sites = defaultdict(set)
    checks = defaultdict(set)
    registered = imported.copy()
    first = {}
    attempts = Counter()
    when = defaultdict(list)
    for j, d in enumerate(ds):
        assert d["offset"] == total
        o = d["initial"]
        cells = {tuple(o["pos"])}
        prev = len(evidence.history)
        for r in d["records"]:
            dec = r["d"]
            kind = dec["kind"]
            events = r["events"]
            costs[kind] += len(events)
            if "values" in dec:
                needs.append(max(v["need"] for v in dec["values"]))
            counts[kind] += 1
            assert not o["dead"] and not o["sleeping"]
            for idx, event in enumerate(events):
                total += 1
                req = event["request"]
                assert req == ("noop" if o["sleeping"] else dec["actions"][idx])
                z = event["after"]
                if req == "do" or req.startswith("move_"):
                    direct = o["facing"] if req == "do" else req[5:]
                    tile = o["near"][direct]
                    dst = site(j, shift(tuple(o["pos"]), direct))
                    if tile not in ("edge", "occupied"):
                        if req == "do":
                            fields = {
                                k: z["inventory"][k] > o["inventory"][k]
                                for k in CHANNELS
                                if o["inventory"][k] < 9
                            }
                            evidence.add(total, "do", tile, dst, fields, kind)
                        else:
                            evidence.add(
                                total,
                                "move",
                                tile,
                                dst,
                                {"reach": z["pos"] != o["pos"] and not z["dead"]},
                                kind,
                            )
                o = z
                cells.add(tuple(o["pos"]))
                stocked += int(
                    not o["dead"]
                    and min(o["inventory"]["food"], o["inventory"]["drink"]) > 0
                )
            if "family" in dec:
                pair = dec["family"] + "/" + dec["tile"]
                pos = tuple(dec["dst"])
                assert pos[0] == j
                ok = (
                    not o["dead"]
                    and site(j, o["pos"]) == pos
                    and len(events) == len(dec["actions"])
                )
                assert ok == r["result"]["success"]
                if kind == "practice":
                    assert pair not in registered and pair not in frozen
                    if ok:
                        frozen[pair] = dec["program"]
                    sites[pair].add(pos)
                    attempts[dec["family"]] += 1
                if kind == "check":
                    assert pair not in registered and frozen[pair] == dec["program"]
                    if not ok:
                        del frozen[pair]
                    assert pos not in sites[pair] | checks[pair]
                    checks[pair].add(pos)
                    if not ok:
                        sites[pair].update(checks[pair])
                        checks[pair].clear()
                    assert bool(r["result"]["registered"]) == (len(checks[pair]) == 2)
                    if r["result"]["registered"]:
                        registered[pair] = (total, dec["program"])
                if kind == "reuse":
                    success += int(ok)
                    if pair in imported:
                        import_calls += 1
                        ok_import += int(ok)
                    t, program = registered[pair]
                    assert t < total and program == dec["program"]
                    if ok:
                        first.setdefault(pair, total)
                        when[pair].append(total)
        assert total == d["offset"] + d["steps"] and d["j"] == j
        assert evidence.history[prev:] == d["evidence"]
        assert o["dead"] or d["steps"] == LIMIT or total == budget
        deaths += int(o["dead"])
        visits += len(cells)
    assert total == budget == sum(costs.values())
    metrics = dict(
        steps=total,
        lives=len(ds),
        deaths=deaths,
        stocked=stocked,
        visited=visits,
        practice=costs["practice"],
        check=costs["check"],
        development=costs["practice"] + costs["check"],
        reuse=costs["reuse"],
        calls=counts["reuse"],
        success=success,
        imported=len(imported),
        import_calls=import_calls,
        import_success=ok_import,
        new=len(registered) - len(imported),
        first_use=min(first.values(), default=budget + 1),
        first_new=min((t for t, p in registered.values() if t), default=budget + 1),
        care=costs["care"],
        probe=costs["probe"],
        walk=costs["walk"],
        wait=costs["wait"],
        opportunities=len(needs),
    )
    assert not set(costs) - {
        "practice",
        "check",
        "reuse",
        "care",
        "probe",
        "walk",
        "wait",
    }
    return metrics, registered


def verify(stage, i, arm):
    path = base(stage, i, arm)
    m = load(path.with_suffix(".json"))
    assert load(path.with_suffix(".repeat"))["sha"] == digest(path.with_suffix(".json"))
    assert m["lock"] == digest(
        ROOT / ("development.json" if stage == "cal" else "freeze.json")
    )
    return m, artifacts(stage, i, arm)


def audit(stage, i):
    assert stage in ("cal", "donor", "target", "craft")
    stats = {}
    maps = {}
    bank = {}
    if stage == "target":
        path = base("donor", i, "cold").with_suffix(".json")
        assert digest(path) == load(ROOT / "donor-gate.json")["donors"][i]
        bank = load(path)["bank"]
    for arm in ARMS[stage]:
        m, ds = verify(stage, i, arm)
        initial = select(bank, arm, i)
        assert sha256(encode(initial)).hexdigest() == m["initial"]
        if stage == "target":
            assert m["parent"] == digest(path)
        stats[arm], registered = validate(ds, initial)
        assert stats[arm]["reuse"] == m["paid"]
        if arm in ("first24", "dyn24"):
            assert m["paid"] <= 24
        if arm in ("no_use", "reuse"):
            assert not m["paid"]
        if stage == "donor":
            modules = m["bank"]["S"]
            assert {x["family"] + "/" + x["tile"]: x["program"] for x in modules} == {
                k: v for k, (t, v) in registered.items()
            }
            Transfer(0, "KS", 8, m["bank"])
            rows = Counter()
            hits = Counter()
            for d in ds:
                for t, op, z, f, y, src, sid in d["evidence"]:
                    rows[op, z, f] += 1
                    hits[op, z, f] += y
            assert m["bank"]["K"]["rows"] == [[*k, v, hits[k]] for k, v in rows.items()]
        for j, d in enumerate(ds):
            assert list(seeds(stage, i, j)) == d["seeds"]
            assert maps.setdefault(str(j), d["map_sha"]) == d["map_sha"]
    publish(ROOT / stage / f"audit-{i}.json", dict(stats=stats, maps=maps))


def gate(donor):
    ids = set()
    for stage in ("cal", "donor") if donor else ("cal", "donor", "target", "craft"):
        for i in range(STAGES[stage]):
            d = load(ROOT / stage / f"audit-{i}.json")
            assert list(d["stats"]) == list(ARMS[stage])
            for j, value in d["maps"].items():
                assert value not in ids
                ids.add(value)
    out = dict(
        lock=digest(ROOT / "freeze.json"),
        donors=[
            digest(base("donor", i, "cold").with_suffix(".json"))
            for i in range(STAGES["donor"])
        ],
        maps=sorted(ids),
    )
    publish(ROOT / ("donor-gate.json" if donor else "release.json"), out)


def freeze():
    import numpy, mars, crafter

    spec = load(ROOT / "development.json")
    assert all(digest(Path(k)) == v for k, v in spec["files"].items())
    for f in [
        "docs/mars-transfer-v26-20261224/protocol.md",
        "experiments/audit_mars_transfer_v26.py",
        "experiments/stats_mars_transfer_v26.py",
        "experiments/stats_mars_icml_v25.py",
        str(SOURCE),
    ]:
        spec["files"][f] = digest(Path(f))
    for mod in list(sys.modules.values()) + [mars, crafter]:
        if not getattr(mod, "__file__", None):
            continue
        f = Path(mod.__file__).resolve()
        if (
            f.is_relative_to(Path.cwd() / "src")
            or f.is_relative_to(Path.cwd() / "experiments")
            or f.parent in [Path(mars.__file__).parent, Path(crafter.__file__).parent]
        ):
            if f.suffix == ".py":
                spec["files"][str(f)] = digest(f)
    seen = set()
    for stage, n in STAGES.items():
        for i in range(n):
            for j in (
                range(4200)
                if "panel" not in stage
                else [r * 100 + k for r in range(4) for k in range(20)]
            ):
                ident = hash((seeds(stage, i, j)[0], 1)) % (2**31 - 1)
                assert ident not in seen
                seen.add(ident)
    rate = load(ROOT / "calibration.json")["rate"]
    assert rate in GRID
    spec.update(
        stages=STAGES,
        arms={k: list(v) for k, v in ARMS.items()},
        rate=rate,
        calibration=digest(ROOT / "calibration.json"),
        world_ids=len(seen),
        python=sys.version,
        exe=sys.executable,
        numpy=numpy.__version__,
        device="CPU",
        host=platform.node(),
    )
    publish(ROOT / "freeze.json", spec)


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "gate":
        gate(sys.argv[2] == "donor")
    else:
        audit(sys.argv[1], int(sys.argv[2]))
