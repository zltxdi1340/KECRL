"""Replay public decisions and independently count version-matched trajectories."""

import gzip, json, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from experiments import mars_cold_v32 as c
from experiments.stats_mars_icml_v25 import contrast, BOOT
from src.environments.mars_life_v19 import effective
from src.skills.mars_tech_v31 import achieved
from experiments.mars_cold_v32 import load, encode, digest


def audit(task):
    stage, row = task
    i, m = row["i"], row["arm"]
    budget = 840 if stage == "pilot" else c.BUDGET
    path = c.OUT / stage / f"{i}-{m}.gz"
    assert digest(path) == row["sha"]
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert row["maps"] == [l["map_sha"] for l in data["lives"]]
    actor = c.Learner(c.seeds(stage, i, 0)[1], m)
    metrics = Counter()
    tries = {}
    actions = Counter()
    minerals = Counter()
    for j, l in enumerate(data["lives"]):
        assert (
            l["j"] == j
            and l["offset"] == actor.steps
            and l["seeds"] == list(c.seeds(stage, i, j))
        )
        actor.reset(j)
        actor.rng.seed(l["seeds"][2])
        o = l["initial"]
        assert not any(o["inventory"][k] for k in (*c.RESOURCES, *c.TOOLS))
        placed = set()
        for r in l["records"]:
            left = min(420 - actor.steps + l["offset"], budget - actor.steps)
            d = actor.choose(o, left)
            events = r["events"]
            assert 0 < len(events) <= left
            before = o
            for idx, e in enumerate(events):
                a = "noop" if o["sleeping"] else d["actions"][idx]
                assert e["request"] == a and e["action"] == effective(o, a)
                b = e["after"]
                z = o["near"][o["facing"]]
                site = c.shift(tuple(o["pos"]), o["facing"])
                if (
                    a == "place_stone"
                    and b["near"][o["facing"]] == "stone"
                    and z != "stone"
                ):
                    placed.add(tuple(site))
                if (
                    a == "do"
                    and z in ("stone", "coal", "iron", "diamond")
                    and tuple(site) not in placed
                ):
                    hit = b["inventory"][z] > o["inventory"][z] and not b["dead"]
                    tools = (
                        "+".join(
                            sorted(
                                k
                                for k in c.TOOLS
                                if "pickaxe" in k and o["inventory"][k]
                            )
                        )
                        or "none"
                    )
                    minerals[f"{z}/{tools}/{int(hit)}"] += 1
                    metrics["mineral_probes"] += 1
                    metrics["mineral_hits"] += int(hit)
                o = b
            if r["d"].get("aborted"):
                assert (
                    d["kind"] == "probe"
                    and d["actions"][len(events)] == "do"
                    and not c.v.original.aligned(j, o, d)
                )
                d["aborted"] = True
            assert d == r["d"] and actor.menu == r["menu"]
            kind = d["kind"]
            actions[kind] += len(events)
            if kind == "tech_try":
                assert len(events) == 1
                key = d["tech"]
                prices = {x[0]: x for x in actor.menu["technology"]}
                shadow = actor.menu["shadow"]
                assert key in prices
                if m == "recent":
                    assert key == shadow
                idx = 8 if m == "recent" else 4
                rivals = [x[idx] for k, x in prices.items() if k != key]
                value = prices[key][idx]
                if rivals and m != "random_target":
                    assert value >= max(rivals)
                multi = bool(rivals)
                strict = multi and value > max(rivals)
                changed = shadow != key and shadow in prices
                prefers = multi and value > min(rivals)
                flip = (
                    changed
                    and prices[key][4] > prices[shadow][4]
                    and prices[key][8] < prices[shadow][8]
                )
                success = achieved(*key.split("/"), before, o)
                tries[actor.steps + 1] = dict(
                    key=key,
                    multi=multi,
                    strict=strict,
                    changed=changed,
                    prefers=prefers,
                    flip=flip,
                    success=success,
                    shadow=shadow,
                )
                for k, v in tries[actor.steps + 1].items():
                    if type(v) == bool:
                        metrics[k] += int(v)
                metrics["strict_changed"] += int(changed and strict)
                metrics["targets"] += 1
            assert actor.update(before, d, events) == r["result"]
        assert actor.evidence.history == l["evidence"]
        actor.evidence.history = []
        assert actor.steps - l["offset"] == l["steps"] and (
            o["dead"] or l["steps"] == 420 or actor.steps == budget
        )
        metrics["deaths"] += int(o["dead"])
    assert actor.steps == budget == sum(actions.values())
    assert len(actor.native.responses.rows) == data["observations"]
    assert encode(actor.native.events) == encode(data["skills"])
    sets = {
        k: set()
        for k in (
            "seen",
            "qualified",
            "used",
            "later",
            "chain",
            "preferred_chain",
            "strict_chain",
            "later_chain",
            "changed_chain",
            "chosen",
        )
    }
    live = {}
    for e in data["skills"]:
        k = e["key"]
        j = e["j"]
        if e["kind"] == "freeze":
            assert k not in live
            sets["seen"].add(k)
            choice = {}
            if e["origin"] == "tech_try":
                choice = tries[e["t"]]
                assert choice["key"] == k and choice["success"]
                sets["chosen"].add(k)
            live[k] = dict(start=e, checks=[], choice=choice)
            continue
        a = live[k]
        assert all(a["start"][x] == e[x] for x in ("version", "ref"))
        if e["kind"] == "check":
            assert j > a["start"]["j"] and j not in a["checks"] and len(a["checks"]) < 2
            if not e["ok"]:
                assert e["rejected"] and "module" not in e
                metrics["rejected"] += 1
                del live[k]
                continue
            a["checks"].append(j)
            assert ("module" in e) == (len(a["checks"]) == 2)
            if "module" in e:
                sets["qualified"].add(k)
            continue
        assert e["kind"] == "use" and len(a["checks"]) == 2
        if not e["ok"]:
            metrics["failed_use"] += 1
            continue
        sets["used"].add(k)
        later = j > a["checks"][-1]
        if later:
            sets["later"].add(k)
        if a["choice"].get("multi"):
            sets["chain"].add(k)
            for name, ok in [
                ("later_chain", later),
                ("preferred_chain", a["choice"]["prefers"]),
                ("strict_chain", a["choice"]["strict"]),
                ("changed_chain", a["choice"]["changed"]),
            ]:
                if ok:
                    sets[name].add(k)
    assert sets["qualified"] == set(actor.native.qualified)
    metrics.update({k: len(s) for k, s in sets.items()})
    metrics.update(
        lives=len(data["lives"]), checks=actions["tech_check"], uses=actions["tech_use"]
    )
    return dict(
        i=i,
        arm=m,
        metrics=dict(metrics),
        sets={k: sorted(s) for k, s in sets.items()},
        actions=dict(actions),
        minerals=dict(minerals),
    )


def check(stage, write=False):
    assert __debug__ and stage in ("pilot", "open")
    folder = c.OUT / stage
    gate = load(folder / "gate.json")
    design = load(folder / "design.json")
    assert gate["design"] == digest(folder / "design.json") and all(
        digest(Path(p)) == h for p, h in design["files"].items()
    )
    assert c.files().items() <= design["files"].items()
    n = 2 if stage == "pilot" else c.N
    assert (
        design["n"] == n
        and design["budget"] == (840 if stage == "pilot" else c.BUDGET)
        and design["arms"] == list(c.ARMS)
    )
    assert [(r["i"], r["arm"]) for r in gate["rows"]] == [
        (i, m) for i in range(n) for m in c.ARMS
    ]
    maps = {}
    for r in gate["rows"]:
        for j, h in enumerate(r["maps"]):
            assert maps.setdefault((r["i"], j), h) == h
    known = c.excluded()
    if stage == "open":
        known.update(load(c.OUT / "pilot" / "gate.json")["maps"])
    assert (
        len(maps) == len(set(maps.values()))
        and sorted(maps.values()) == gate["maps"]
        and known.isdisjoint(maps.values())
    )
    with ProcessPoolExecutor(min(c.WORKERS, len(gate["rows"]))) as pool:
        rows = list(pool.map(audit, [(stage, r) for r in gate["rows"]]))
    sums = {}
    for m in c.ARMS:
        group = [r for r in rows if r["arm"] == m]
        sums[m] = dict(
            totals={
                k: sum(r["metrics"].get(k, 0) for r in group)
                for k in sorted(set().union(*(r["metrics"] for r in rows)))
            },
            counts={
                k: dict(Counter(z for r in group for z in r["sets"][k]))
                for k in rows[0]["sets"]
            },
            minerals=dict(sum((Counter(r["minerals"]) for r in group), Counter())),
        )
    vs = {}
    for m in c.ARMS[1:]:

        def values(arm):
            return [r["metrics"]["chain"] for r in rows if r["arm"] == arm]

        vs[m] = contrast([a - b for a, b in zip(values(c.ARMS[0]), values(m))])
    result = dict(
        gate=digest(folder / "gate.json"),
        bootstrap=BOOT,
        rows=rows,
        summary=sums,
        paired=vs,
    )
    if write:
        c.publish(folder / "audit.json", json.loads(encode(result)))
    elif stage == "open":
        assert json.loads(encode(result)) == load(folder / "audit.json")
    print("OK", stage, len(rows), vs)


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2:] == ["publish"])
