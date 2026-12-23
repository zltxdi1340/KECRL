"""Blind replay audit and paired summaries. All labels are evaluation-only."""

from collections import Counter
from copy import copy
from hashlib import sha256
from pathlib import Path
from statistics import mean
import json, sys, random
from experiments.audit_mars_growth_v21 import Prior, check_trial
from experiments.audit_mars_return_v18 import paired
from experiments.mars_growth_v21_long import (
    ARMS,
    ROOTS,
    PREFIX,
    LIMIT,
    LIVES,
    Memory,
    Learner,
    seeds,
    VERSION,
)

WINDOWS = ((0, 12), (12, 32), (32, 56), (56, 80), (80, 100))


def shadow(agent, o, variant, decision):
    # Intervene on one ranking term or candidate at the same pre-decision state.
    other = copy(agent)
    other.m = copy(agent.m)
    if variant == "shortage":
        other.m.level_harm = Counter()
    elif variant == "cost":
        other.m.cost = Counter()
    elif variant == "remove":
        other.m.fx = copy(agent.m.fx)
        other.m.fx.live = dict(agent.m.fx.live)
        del other.m.fx.live[decision["token"], decision["k"]]
    else:
        raise ValueError(variant)
    other.visits = agent.visits.copy()
    other.rng = random.Random(0)
    other.rng.setstate(agent.rng.getstate())
    return other.choose(o)


def measure(d, m, prior, key):
    j = d["j"]
    name = d["arm"]
    agent = Learner(m, j, d["seeds"][2], d["actions"], name != "no_risk")
    o = d["initial"]
    assert o["pos"] == [0, 0] and not o["terminal"] and not o["busy"]
    assert m.digest() == d["begin"] and m.terminal_index == d["hypothesis"]
    channels = key["channels"]
    h, f, w, e = (channels.index(k) for k in ("health", "food", "drink", "energy"))
    hyp = m.terminal_index
    frozen = {tile: m.risk(tile) for tile in key["tiles"].values()}
    c = Counter()
    c["identified"] = int(hyp == h)
    c["unknown"] = int(hyp is None)
    agent.start(o)
    cells = {(0, 0)}
    t = 0
    old = []
    errors = []
    for row in d["records"]:
        dec = row["d"]
        mode = dec["mode"]
        es = row["events"]
        assert es and not o["busy"] and not o["terminal"]
        if mode == "reuse" and dec["k"] == e:
            assert dec["token"] == -1 and key["actions"][dec["a"]] == "sleep"
            c["sleep_same_rank"] += int(shadow(agent, o, "shortage", dec) == dec)
            c["sleep_same_cost"] += int(shadow(agent, o, "cost", dec) == dec)
            alt = shadow(agent, o, "remove", dec)
            c["sleep_no_rival"] += int(alt["mode"] not in ("check", "reuse", "orient"))
            c["sleep_when_near_risk"] += int(
                max(m.risk(v) for v in o["adjacent"]) > 0.075
            )
            c["sleep_calls"] += 1
            c["sleep_ok"] += int(row["result"]["ok"])
            c["sleep_terminal"] += int(es[-1]["terminal"])
        assert agent.choose(o) == dec
        cell = (t // 40, o["pos"][0] // 8, o["pos"][1] // 8)
        old.append((cell, o["values"], es[0]["values"]))
        if hyp is not None:
            base = prior.predict(cell, hyp)
            local = min(1, base + max(frozen[tile] for tile in o["adjacent"]))
            y = int(es[0]["values"][h] < o["values"][h])
            errors.append(((base - y) ** 2, (local - y) ** 2))
        start = o
        c[mode] += 1
        for after in es:
            assert t < LIMIT and not o["terminal"]
            t += 1
            living = not after["terminal"]
            c["alive"] += living
            c["forced"] += o["busy"]
            c["busy_death"] += int(o["busy"] and not living)
            c["stocked"] += int(
                living and min(after["values"][f], after["values"][w]) > 0
            )
            cells.add(tuple(after["pos"]))
            for k in (f, w, e):
                c[channels[k] + "_events"] += int(after["values"][k] > o["values"][k])
            o = after
        if mode in ("check", "reuse"):
            s = m.fx.live[dec["token"], dec["k"]]
            assert s["born"] < j and all(n < j for n, _ in s["checks"])
            assert s["span"] == dec["span"] and s["action"] == dec["a"]
            assert bool(s["module"]) == (mode == "reuse")
            context = -1 if es[0]["busy"] else start["adjacent"][start["facing"]]
            ok = (
                not o["terminal"]
                and not o["busy"]
                and start["pos"] == o["pos"]
                and start["facing"] == o["facing"]
                and context == dec["token"]
                and o["values"][dec["k"]] > start["values"][dec["k"]]
            )
            assert row["result"]["ok"] == ok
            if ok:
                field = channels[dec["k"]]
                c[field + "_" + mode] += 1
                action = key["actions"][dec["a"]]
                if field == "food":
                    assert action == "do" and context in (
                        key["tiles"]["ripe-plant"],
                        key["tiles"]["cow"],
                    )
                elif field == "drink":
                    assert action == "do" and context == key["tiles"]["water"]
                elif field == "energy":
                    assert action == "sleep" and context == -1
        assert agent.learn(start, dec, es) == row["result"]
    assert m.digest() == d["end"] and m.terminal_index == d["terminal_guess"]
    assert t == d["steps"] and (t == LIMIT or o["terminal"])
    for trial in m.fx.history:
        check_trial(trial)
        if trial["module"]:
            c[channels[trial["k"]] + "_modules"] += 1
    prior.add(old)
    c.update(
        steps=t, visited=len(cells), wall=d["wall"], censored=int(not o["terminal"])
    )
    if errors:
        c["brier_base"] = mean(a for a, b in errors)
        c["brier_local"] = mean(b for a, b in errors)
        c["brier_diff"] = c["brier_base"] - c["brier_local"]
    return dict(c)


def audit_root(old, root, i):
    assert __debug__
    key = json.loads((old / "replay" / str(i) / "key.json").read_text())
    prev = json.loads((old / "replay" / str(i) / "audit.json").read_text())
    maps = set()
    traces = {}
    results = {a: [] for a in ARMS}
    mem = {a: Memory() for a in ARMS}
    priors = {a: Prior() for a in ARMS}
    for j in range(LIVES):
        ref = None
        for a in ARMS:
            base = old if j < PREFIX else root
            raw = (base / "run" / str(i) / f"{j}-{a}" / "trace.json").read_bytes()
            d = json.loads(raw)
            assert (d["arm"], d["j"], d["i"], d["limit"]) == (a, j, i, LIMIT)
            assert d["version"] == ("v21" if j < PREFIX else VERSION)
            assert tuple(d["seeds"]) == seeds(i, j)
            if j >= PREFIX:
                traces[f"{i}/{j}/{a}"] = sha256(raw).hexdigest()
            if a == "reset":
                mem[a] = Memory()
                priors[a] = Prior()
            identity = (d["map_sha"], d["initial"], d["actions"], d["config"])
            if ref is None:
                ref = identity
            assert ref == identity
            r = measure(d, mem[a], priors[a], key)
            if j < PREFIX:
                orig = prev["rows"][a][j]
                for k in (
                    "alive",
                    "steps",
                    "forced",
                    "visited",
                    "stocked",
                    "food_events",
                    "drink_events",
                    "energy_events",
                    "brier_diff",
                ):
                    assert r.get(k, 0) == orig.get(k, 0)
            results[a].append(r)
        maps.add(ref[0])
    assert len(maps) == LIVES
    with (root / "audit" / f"{i}.json").open("x") as f:
        json.dump(
            dict(rows=results, maps=sorted(maps), traces=traces), f, allow_nan=False
        )
    print("AUDIT", i, flush=True)


def period(rs, lo, hi):
    assert len(rs) == LIVES and 0 <= lo < hi <= LIVES
    selected = rs[lo:hi]
    return {
        k: mean(r.get(k, 0) for r in selected) for k in sorted(set().union(*selected))
    }


def summary(root, log):
    assert __debug__
    matched = {}
    for line in (log / "replay.log").read_text().splitlines():
        if line.startswith("MATCH "):
            _, i, j, a, n, digest = line.split()
            idx = f"{i}/{j}/{a}"
            assert idx not in matched
            matched[idx] = (digest, int(n))
    maps = set()
    results = {a: [] for a in ARMS}
    for i in range(ROOTS):
        doc = json.loads((root / "audit" / f"{i}.json").read_text())
        assert maps.isdisjoint(doc["maps"])
        maps.update(doc["maps"])
        for a, seq in doc["rows"].items():
            for j, r in enumerate(seq[PREFIX:], PREFIX):
                idx = f"{i}/{j}/{a}"
                assert matched.pop(idx) == (doc["traces"][idx], r["steps"])
            results[a].append(seq)
    assert not matched and len(maps) == ROOTS * LIVES
    windows = {}
    endpoints = {}
    for arm, rows in results.items():
        windows[arm] = []
        for lo, hi in WINDOWS:
            cells = [period(rs, lo, hi) for rs in rows]
            agg = {
                k: mean(r.get(k, 0) for r in cells) for k in sorted(set().union(*cells))
            }
            windows[arm].append(agg)
            print(
                arm,
                lo + 1,
                hi,
                *(
                    round(agg.get(k, 0), 4)
                    for k in (
                        "alive",
                        "stocked",
                        "visited",
                        "forced",
                        "busy_death",
                        "sleep_calls",
                        "sleep_ok",
                        "food_events",
                        "drink_events",
                        "avoid",
                        "censored",
                    )
                ),
            )
        endpoints[arm] = []
        for seq in rows:
            last = period(seq, 80, 100)
            last["growth"] = last["alive"] - period(seq, 12, 32)["alive"]
            endpoints[arm].append(last)
        print(
            "module roots",
            arm,
            [
                (key, sum(bool(rs[-1].get(key, 0)) for rs in rows))
                for key in ("food_modules", "drink_modules", "energy_modules")
            ],
        )
    comp = {
        a: {
            k: paired(endpoints["continual"], endpoints[a], k)
            for k in ("alive", "growth", "forced", "busy_death", "stocked", "visited")
        }
        for a in ARMS[1:]
    }
    print(comp)
    with (root / "summary.json").open("x") as f:
        json.dump(
            dict(windows=windows, endpoints=endpoints, comparisons=comp),
            f,
            allow_nan=False,
            indent=2,
        )


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        summary(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        audit_root(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
