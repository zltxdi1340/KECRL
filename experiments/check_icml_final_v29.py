"""Check ordinary movement arithmetic and starting state before scoring."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import isclose
from experiments.stats_icml_final_v29 import (
    ROOT,
    read,
    load,
    digest,
    N,
    ARMS,
    check_lock,
)
from src.algorithms.mars_ab_v23 import shift


def verify_menu(task):
    i, arm, mode = task
    donor, _ = read("donor", i, "cold", "full")
    meta, ds = read("target", i, arm, mode)
    counts, hits, attempts, loss = Counter(), Counter(), Counter(), Counter()
    walk = {}
    if "K" in arm:
        for op, z, f, n, h in donor["bank"]["K"]["rows"]:
            if op == "move":
                counts[z], hits[z] = n, h
        walk.update(donor["bank"]["K"]["walk"])
        for z, stats in donor["motion"].items():
            attempts[z], loss[z] = stats["attempts"], stats["loss"]
    tally = Counter()
    for doc in ds:
        o = doc["initial"]
        visits = Counter()
        spent = set()
        for r in doc["records"]:
            visits[tuple(o["pos"])] += 1
            dec = r["d"]
            expected = {}
            if dec["kind"] != "care":
                for dr, z in o["near"].items():
                    if z in ("edge", "occupied"):
                        continue
                    dest = shift(tuple(o["pos"]), dr)
                    n = counts[z]
                    harm = loss[z] / attempts[z] if attempts[z] else 0
                    if walk.get(z, True):
                        if mode == "legacy" or not n:
                            s = 0.30 if z not in walk else 0.07 / (1 + visits[dest])
                        else:
                            s = 0.07 * hits[z] / n / (1 + visits[dest]) - 0.32 * harm
                        expected[dr] = s
                    elif mode not in ("legacy", "risk") and (dest, z) not in spent:
                        # Expected squared change of posterior mean, from both outcomes.
                        p = (1 + hits[z]) / (n + 2)
                        delta = (
                            p * ((2 + hits[z]) / (n + 3) - p) ** 2
                            + (1 - p) * ((1 + hits[z]) / (n + 3) - p) ** 2
                        )
                        s = 0.32 * (36 * delta - harm) - 0.045
                        if s > 0:
                            expected[dr] = s
            actual = [(d, s) for k, d, _, s in r["menu"]["hard"] if k == "walk"]
            assert len(actual) == len(expected) and set(dict(actual)) == set(expected)
            assert all(isclose(s, expected[d], abs_tol=1e-12) for d, s in actual)
            tally["menus"] += 1
            tally["walk_offers"] += len(actual)
            if dec["kind"] == "walk":
                assert dec["score"] > 0 and isclose(
                    expected[dec["direction"]], dec["score"], abs_tol=1e-12
                )
                z = dec["tile"]
                assert (dec.get("purpose") == "verify") == (walk.get(z) is False)
                if dec.get("purpose") == "verify":
                    tally["verify"] += 1
                    tally["sparse"] += int(counts[z] in (1, 2))
                    tally["failed"] += int(
                        not r["events"][0]["after"]["dead"]
                        and o["pos"] == r["events"][0]["after"]["pos"]
                    )
            for e in r["events"]:
                after = e["after"]
                if e["request"].startswith("move_"):
                    dr = e["request"][5:]
                    z = o["near"][dr]
                    if z not in ("edge", "occupied"):
                        pos = shift(tuple(o["pos"]), dr)
                        alive = not after["dead"]
                        moved = o["pos"] != after["pos"]
                        if (pos, z) not in spent:
                            counts[z] += 1
                            hits[z] += int(alive and moved)
                            spent.add((pos, z))
                        if alive:
                            walk[z] = moved
                        attempts[z] += 1
                        hp = o["inventory"]["health"]
                        loss[z] += (
                            1
                            if not alive
                            else max(0, hp - after["inventory"]["health"]) / max(hp, 1)
                        )
                o = after
    assert tally["verify"] == meta["metrics"].get("checks", 0)
    assert tally["failed"] == meta["metrics"].get("check_blocked", 0)
    return tally


from experiments.icml_final_v29 import select, encode, sha256, publish


def one(task):
    i, a, m = task
    src, _ = read("donor", i, "cold", "full")
    b = select(src["bank"], a, i)
    e = src["motion"] if "K" in a else {}
    meta = load(ROOT / "target" / f"{i}-{a}-{m}.json")
    assert meta["start"] == sha256(encode([b, e])).hexdigest()
    assert meta["parent"] == digest(ROOT / "donor" / f"{i}-cold-full.json")
    return verify_menu(task)


if __name__ == "__main__":
    check_lock()
    with ProcessPoolExecutor(max_workers=20) as pool:
        tally = sum(
            pool.map(one, [(i, a, m) for i in range(N) for a, m in ARMS]), Counter()
        )
    publish(
        ROOT / "online-audit.json",
        dict(target=digest(ROOT / "target.json"), tally=dict(tally)),
    )
    print("online audit passed", tally, flush=True)
