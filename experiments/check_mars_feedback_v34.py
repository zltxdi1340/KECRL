"""Replay all decisions and recompute root outcomes from public transitions."""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip, json, sys
import numpy as np
from experiments import mars_feedback_v34 as f
from experiments.mars_feedback_v34 import v, TARGETS
from experiments.stats_mars_icml_v25 import contrast, BOOT
from src.skills.mars_tech_v31 import achieved
from src.environments.mars_life_v19 import effective

MINS = ("stone", "coal", "iron", "diamond")


def censor(keys, times, budget):
    return (
        sum(times.get(k, budget) for k in keys) / len(keys) if keys else float(budget)
    )


class Outcomes:
    def __init__(self):
        self.failed = set()
        self.success = defaultdict(set)
        self.effects = defaultdict(set)
        self.hits = Counter()
        self.origins = Counter()

    def add(self, j, sites, a, act, b, kind):
        z = a["near"][a["facing"]]
        dst = tuple(v.shift(tuple(a["pos"]), a["facing"]))
        if act == "place_stone" and z != "stone" and b["near"][a["facing"]] == "stone":
            sites.add(dst)
        if (
            a["dead"]
            or a["sleeping"]
            or b["dead"]
            or b["pos"] != a["pos"]
            or b["facing"] != a["facing"]
        ):
            return
        if act in TARGETS:
            k = TARGETS[act]
            if achieved(*k.split("/"), a, b):
                self.effects[k].add(j)
        if act != "do" or dst in sites:
            return
        for item in v.RESOURCES:
            if achieved("acquire", item, a, b):
                self.effects["acquire/" + item].add(j)
        if z not in MINS or a["inventory"][z] >= 9:
            return
        picks = tuple(
            k for k in v.TOOLS if k.endswith("_pickaxe") and a["inventory"][k]
        )
        hit = achieved("acquire", z, a, b)
        if not picks and not hit:
            self.failed.add(z)
        if hit:
            self.hits[z] += 1
            self.origins[kind] += 1
            if len(picks) == 1 and z in self.failed:
                self.success[z, picks[0]].add(j)

    def repeated(self):
        return {z for (z, tool), js in self.success.items() if len(js) >= 2}

    def multiple(self):
        return {k for k, js in self.effects.items() if len(js) >= 2}


def read(stage, row):
    path = f.OUT / stage / f"{row['i']}-{row['arm']}.gz"
    assert v.digest(path) == row["sha"]
    data = json.loads(gzip.decompress(path.read_bytes()))
    assert row["maps"] == [d["map_sha"] for d in data["lives"]]
    return data


def replay(stage, i, a, data, obs, post):
    offset = a.steps
    budget = f.STAGES[stage][2 if post else 1]
    start = len(a.native.events)
    stats = Counter()
    active = set()
    positions = set()
    feasible = iter(data["feasible"])
    for j, l in enumerate(data["lives"]):
        assert (
            l["j"] == j
            and l["offset"] == a.steps
            and l["seeds"] == list(f.seeds(stage, i, j, post=post))
        )
        a.reset(j)
        a.rng.seed(l["seeds"][2])
        o = l["initial"]
        sites = set()
        assert not any(o["inventory"][k] for k in (*v.RESOURCES, *v.TOOLS))
        positions.add((j, tuple(o["pos"])))
        for r in l["records"]:
            left = min(420 + l["offset"] - a.steps, budget + offset - a.steps)
            d = a.choose(o, left)
            ev = r["events"]
            assert 0 < len(ev) <= left
            before = o
            for n, e in enumerate(ev):
                act = "noop" if o["sleeping"] else d["actions"][n]
                assert e["request"] == act and e["action"] == effective(o, act)
                b = e["after"]
                positions.add((j, tuple(b["pos"])))
                if act in TARGETS:
                    name, ok = next(feasible)
                    assert name == act
                    if d["kind"] == "tech_try":
                        stats["invalid"] += int(not ok)
                        stats["hit"] += int(achieved(*TARGETS[act].split("/"), o, b))
                obs.add(a.j, sites, o, act, b, d["kind"])
                o = b
            if r["d"].get("aborted"):
                assert (
                    d["kind"] == "probe"
                    and d["actions"][len(ev)] == "do"
                    and not v.v.original.aligned(a.j, o, d)
                )
                d["aborted"] = True
            assert r["d"] == d and a.menu == r["menu"]
            stats[d["kind"]] += len(ev)
            if d["kind"] == "tech_try":
                active.add(d["tech"])
            assert a.update(before, d, ev) == r["result"]
        assert (
            a.steps - l["offset"] == l["steps"] and a.evidence.history == l["evidence"]
        )
        a.evidence.history = []
        assert o["dead"] or l["steps"] == 420 or a.steps == offset + budget
        stats["deaths"] += int(o["dead"])
    assert next(feasible, None) is None and a.steps == offset + budget
    assert v.encode(a.native.events[start:]) == v.encode(data["events"])
    if a.arm == "no_reuse":
        assert not stats["tech_use"]
    stats.update(
        positions=len(positions), lives=len(data["lives"]), targets=len(active)
    )
    return stats


def audit(task):
    stage, rows = task
    i = rows[0]["i"]
    _, w, b = f.STAGES[stage]
    a = f.Fork(f.seeds(stage, i, 0, post=False)[1], "persistent")
    obs = Outcomes()
    replay(stage, i, a, read(stage, rows[0]), obs, False)
    keys = set(TARGETS.values()) - a.native.versions.keys()
    pending = set(a.native.pending)
    scores = {}
    for row in rows[1:]:
        m = row["arm"]
        x = f.fork(a, m)
        current = f.deepcopy(obs)
        data = read(stage, row)
        s = replay(stage, i, x, data, current, True)
        first = {}
        final = {}
        for e in data["events"]:
            t = e["t"] - w
            assert 1 <= t <= b
            k = e["key"]
            if e["kind"] == "freeze":
                first.setdefault(k, t)
            if "module" in e:
                assert k not in final and e["kind"] == "check" and e["ok"]
                final[k] = t
        assert set(final) == set(x.native.qualified) - set(a.native.qualified)
        assert all(k in first and first[k] < t for k, t in final.items() if k in keys)
        new = current.repeated() - obs.repeated()
        hits = current.hits - obs.hits
        origins = current.origins - obs.origins
        s.update(
            registration=censor(keys, final, b),
            discovery=censor(keys, first, b),
            first_registration=min([final[k] for k in keys & final.keys()] + [b]),
            first_discovery=min([first[k] for k in keys & first.keys()] + [b]),
            registered=len(keys & final.keys()),
            discovered=len(keys & first.keys()),
            prior_pass=len(pending & final.keys()),
            any_registration=int(bool(keys & final.keys())),
            new_minerals=len(new),
            new_effects=len(current.effects.keys() - obs.effects.keys()),
            new_repeated=len(current.multiple() - obs.multiple()),
            first_minerals=len(current.hits.keys() - obs.hits.keys()),
            hits=sum(hits.values()),
            unique=len(hits),
        )
        scores[m] = dict(
            metrics=dict(s),
            first=first,
            final=final,
            new=sorted(new),
            hits=dict(hits),
            origins=dict(origins),
            evidence={
                z + "/" + tool: sorted(js) for (z, tool), js in current.success.items()
            },
        )
    return dict(
        i=i,
        unknown=sorted(keys),
        prior=sorted(obs.repeated()),
        pending=sorted(pending),
        qualified=sorted(a.native.qualified),
        scores=scores,
    )


def paired(d):
    res = contrast(d)
    x = (
        np.random.default_rng(250311)
        .choice(np.array(d, dtype=float), (BOOT, len(d)))
        .mean(axis=1)
    )
    res["wide"] = np.quantile(x, [0.0125, 0.9875]).tolist()
    return res


def summarize(rows):
    metrics = [
        "registration",
        "discovery",
        "first_registration",
        "first_discovery",
        "registered",
        "discovered",
        "prior_pass",
        "any_registration",
        "tech_try",
        "invalid",
        "hit",
        "tech_check",
        "tech_use",
        "new_minerals",
        "new_effects",
        "new_repeated",
        "first_minerals",
        "hits",
        "unique",
        "positions",
        "deaths",
        "lives",
        "care",
        "targets",
    ]

    def values(m, k):
        return [r["scores"][m]["metrics"].get(k, 0) for r in rows]

    totals = {m: {k: sum(values(m, k)) for k in metrics} for m in f.ARMS}
    diffs = {
        m: {
            k: paired([x - y for x, y in zip(values("full", k), values(m, k))])
            for k in metrics
        }
        for m in f.ARMS[1:]
    }
    primary = dict(
        earlier=paired(
            [
                x - y
                for x, y in zip(
                    values("no_context", "registration"), values("full", "registration")
                )
            ]
        ),
        coverage=diffs["no_reuse"]["new_minerals"],
    )
    return dict(totals=totals, diffs=diffs, primary=primary)


def run(stage, write):
    assert __debug__
    p = f.OUT / stage
    cfg = f.design(stage)
    assert v.load(p / "design.json") == cfg
    gate = v.load(p / "gate.json")
    assert gate["design"] == v.digest(p / "design.json") and gate["maps"] == f.maps_for(
        stage, gate["rows"]
    )
    n = 1 + len(f.ARMS)
    with ProcessPoolExecutor(cfg["n"]) as pool:
        rows = list(
            pool.map(
                audit,
                [
                    (stage, gate["rows"][i : i + n])
                    for i in range(0, len(gate["rows"]), n)
                ],
            )
        )
    result = dict(gate=v.digest(p / "gate.json"), rows=rows, **summarize(rows))
    if write:
        v.publish(p / "audit.json", result)
    assert result == v.load(p / "audit.json")
    print("OK", stage, len(rows), result["primary"])


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] == ["publish"])
