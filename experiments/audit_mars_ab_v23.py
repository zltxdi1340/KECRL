"""Reconstruct predictions from public records and score separately on held-out probes."""

import json, gzip, sys, math, os, random
from pathlib import Path
from hashlib import sha256
from statistics import mean
from collections import defaultdict, Counter
from itertools import product
import numpy as np
from experiments.mars_ab_v23 import GROUPS, PANELS, seeds, tasks, LIMIT, SOURCE
from src.algorithms.mars_ab_v23 import Risk, Evidence, site, shift, CHANNELS


def load(f):
    return json.loads(f.read_bytes())


def traces(root, stage, i, group, arm):
    path = root / stage / f"{i}-{group}-{arm}"
    src, rep = [load(path / (mode + ".json")) for mode in ("run", "repeat")]
    assert src["rows"] == rep["rows"] and src["directory"] != rep["directory"]
    assert src["config"] == rep["config"] == sha256(SOURCE.read_bytes()).hexdigest()
    assert src["python"] == rep["python"] and src["numpy"] == rep["numpy"]
    seen = set()
    for n, (f, digest, steps) in enumerate(src["rows"]):
        raw = gzip.decompress((path / src["directory"] / f).read_bytes())
        assert sha256(raw).hexdigest() == digest and f not in seen
        seen.add(f)
        d = json.loads(raw)
        assert (
            d["stage"],
            d["root"],
            d["group"],
            d["arm"],
            d["version"],
            d["config"],
        ) == (stage, i, group, arm, "v23", src["config"])
        assert d["steps"] == steps > 0 and f == str(d["j"]) + "/trace.json.gz"
        if arm != "panel":
            assert d["j"] == n and d["seeds"] == list(seeds(stage, i, group, n))
            assert steps == sum(len(r["events"]) for r in d["records"])
        yield d


def panels(root, stage, i, group):
    cases = list(traces(root, stage, i, group, "panel"))
    assert len(cases) == 2 * len(PANELS[group]) * GROUPS[stage][3]
    for n, d in enumerate(cases):
        rep, k = divmod(n, 2 * len(PANELS[group]))
        key = PANELS[group][k // 2]
        j = 100 * rep + k
        assert d["rep"] == rep and d["j"] == j and d["steps"] == len(d["events"])
        assert d["seed"] == seeds(stage, i, group + "p", rep if group == "A" else j)[0]
        if group == "A":
            assert d["condition"] == key and d["op"] == ("noop", "sleep")[k % 2]
            assert d["steps"] == 24 or d["events"][-1]["terminal"]
            h = d["h"]
            assert d["y"] == int(
                any(o["values"][h] < d["initial"]["values"][h] for o in d["events"])
            )
            if k % 2:
                assert d["initial"] == cases[n - 1]["initial"]
        else:
            assert (
                d["tile"] == key
                and d["kind"] == ("move", "do")[k % 2]
                and d["steps"] == 1
            )
            o, z = d["initial"], d["events"][0]
            assert o["near"][o["facing"]] == key
            assert d["y"] == int(
                (z["pos"] != o["pos"] and not z["dead"])
                if d["kind"] == "move"
                else z["inventory"][d["field"]] > o["inventory"][d["field"]]
            )
    return cases


def cl(curve, keys):
    """Changes on a fixed panel. Positive backward change = improvement."""
    assert len(curve) == 5
    agg = [mean(x.values()) for x in curve]
    return dict(
        curve=agg,
        auc=sum((a + b) / 8 for a, b in zip(agg, agg[1:])),
        forget=(
            mean(curve[-1][k] - min(x[k] for x in curve[1:]) for k in keys)
            if keys
            else None
        ),
        backward=mean(curve[1][k] - curve[-1][k] for k in keys) if keys else None,
        old=len(keys),
    )


def acquisition(ds, panel, arm):
    risk = Risk()
    h = None
    observed = set()
    reg = {}
    checks = defaultdict(list)
    first = {}
    reused = defaultdict(list)
    counted = Counter()
    modules = {}
    elapsed = 0
    frames = []
    snaps = []
    for j, d in enumerate(ds):
        if arm in ("reset", "random"):
            h = None
            risk = Risk()
            checks.clear()
        elif j:
            assert d["begin"] == ds[j - 1]["end"] and d["prior"] == h
        assert d["channels"] == ds[0]["channels"]
        if j % (len(ds) // 4) == 0:
            snaps.append(a_score(risk, h, panel))
        inv = d["channels"]
        assert inv.index("health") == panel[0]["h"]
        o = d["initial"]
        stream = [o]
        before = []
        cells = set()
        metrics = Counter()
        for r in d["records"]:
            dec = r["d"]
            t = len(stream) - 1
            assert not o["busy"] and not o["terminal"]
            before.append((t, dec["a"]))
            start = o
            for z in r["events"]:
                metrics["forced"] += int(o["busy"])
                metrics["stocked"] += int(
                    not z["terminal"]
                    and min(z["values"][inv.index(k)] for k in ("food", "drink")) > 0
                )
                for key in ("food", "drink", "energy"):
                    k = inv.index(key)
                    if z["values"][k] > o["values"][k]:
                        counted[key] += 1
                        observed.add(key)
                stream.append(z)
                o = z
            if dec["mode"] in ("check", "reuse"):
                k = dec["k"]
                name = inv[k]
                spi = dec["spi"]
                result = r["result"]
                valid = (
                    not o["terminal"]
                    and not o["busy"]
                    and o["values"][k] > start["values"][k]
                    and o["pos"] == start["pos"]
                    and start["facing"] == o["facing"]
                    and (
                        -1
                        if r["events"][0]["busy"]
                        else start["adjacent"][start["facing"]]
                    )
                    == dec["token"]
                )
                assert result["ok"] == valid
                if dec["mode"] == "check":
                    checks[spi].append((j, valid))
                    if result["registered"]:
                        assert (
                            len(checks[spi]) == 2
                            and checks[spi][0][0] < j
                            and all(x[1] for x in checks[spi])
                        )
                        reg[spi] = (j, dec["a"], dec["span"], name)
                        modules.setdefault(name, j)
                else:
                    assert (
                        spi in reg
                        and j > reg[spi][0]
                        and reg[spi][1:] == (dec["a"], dec["span"], name)
                    )
                    reused[name].append((j, valid))
                    if valid:
                        first.setdefault(name, elapsed + len(stream) - 1)
        assert len(stream) == d["steps"] + 1 and (o["terminal"] or d["steps"] == LIMIT)
        h = d["hypothesis"]
        if h is not None:
            for t, a in before:
                future = stream[t + 1 : t + 25]
                if len(future) == 24 or future[-1]["terminal"]:
                    risk.add(
                        stream[t],
                        a,
                        t,
                        int(
                            any(x["values"][h] < stream[t]["values"][h] for x in future)
                        ),
                    )
        elapsed += d["steps"]
        frames.append(
            dict(
                alive=d["steps"] - int(o["terminal"]),
                stocked=metrics["stocked"],
                forced=metrics["forced"],
                visited=len({tuple(x["pos"]) for x in stream}),
                death=int(o["terminal"]),
            )
        )
    if arm in ("reset", "random"):
        risk, h = Risk(), None
    snaps.append(a_score(risk, h, panel))
    risk_curve = [x["local"] for x in snaps]
    keys = list(risk_curve[0]) if snaps[1]["ready"] else []
    names = ("food", "drink", "energy")
    early = {k for k in names if any(ok and t < len(ds) // 4 for t, ok in reused[k])}
    late = {
        k for k in names if any(ok and t >= len(ds) * 3 // 4 for t, ok in reused[k])
    }
    return dict(
        steps=elapsed,
        **{k: mean(r[k] for r in frames) for k in frames[0]},
        growth=mean(r["alive"] for r in frames[-len(ds) // 4 :])
        - mean(r["alive"] for r in frames[: len(ds) // 4]),
        first={k: first.get(k) for k in names},
        registered={k: modules.get(k) for k in names},
        coverage=sum(k in first for k in names) / 3,
        events=dict(counted),
        early=len(early),
        late=len(late),
        kept=len(early & late),
        retention=len(early & late) / len(early) if early else None,
        a2=snaps[-1],
        **cl(risk_curve, keys),
    )


def a_score(risk, h, panel):
    data = {k: defaultdict(list) for k in ("frequency", "age", "local")}
    for p in panel:
        vals = risk.predict(p["initial"], p["action"]) if h is not None else [0.5] * 3
        for label, v in zip(data, vals, strict=True):
            data[label][p["condition"] + "/" + p["op"]].append((v - p["y"]) ** 2)
    return {
        **{name: {k: mean(v) for k, v in rows.items()} for name, rows in data.items()},
        "ready": h is not None,
    }


def b_score(events, panel, budget):
    counts = Counter()
    wins = Counter()
    keys = defaultdict(list)
    for p in panel:
        keys[p["kind"], p["tile"], p["field"]].append(p["y"])
    curve = []
    cursor = 0
    for n in range(5):
        while cursor < len(events) and 4 * events[cursor][0] <= budget * n:
            t, kind, tile, k, y, src, site_id = events[cursor]
            cursor += 1
            counts[kind, tile, k] += 1
            wins[kind, tile, k] += y
        score = {}
        for key, ys in keys.items():
            pred = (1 + wins[key]) / (2 + counts[key])
            score["/".join(key)] = mean((pred - y) ** 2 for y in ys)
        if n == 1:
            old = ["/".join(k) for k in keys if counts[k] > 0]
        curve.append(score)
    return dict(
        **cl(curve, old),
        by_item=curve[-1],
        covered=sum(counts[k] > 0 for k in keys),
        supported=sum(
            counts[k] >= 3 and abs((1 + wins[k]) / (2 + counts[k]) - 0.5) >= 0.3
            for k in keys
        ),
        correct_supported=sum(
            counts[k] >= 3
            and abs((1 + wins[k]) / (2 + counts[k]) - mean(keys[k])) <= 0.2
            and len(set(keys[k])) == 1
            for k in keys
        ),
    )


def exploration(ds, panel, budget):
    total = 0
    costs = Counter()
    counts = Counter()
    visits = stocked = deaths = 0
    evidence = Evidence()
    sites = defaultdict(set)
    checks = defaultdict(set)
    registered = {}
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
                    sites[pair].add(pos)
                    attempts[dec["family"]] += 1
                if kind == "check":
                    assert pos not in sites[pair] | checks[pair]
                    checks[pair].add(pos)
                    if not ok:
                        sites[pair].update(checks[pair])
                        checks[pair].clear()
                    assert bool(r["result"]["registered"]) == (len(checks[pair]) == 2)
                    if r["result"]["registered"]:
                        registered[pair] = (total, dec["program"])
                if kind == "reuse":
                    t, program = registered[pair]
                    assert t < total and program == dec["program"]
                    if ok:
                        first.setdefault(pair, total)
                        when[pair].append(total)
        assert evidence.history[prev:] == d["evidence"]
        assert o["dead"] or d["steps"] == LIMIT or total == budget
        deaths += int(o["dead"])
        visits += len(cells)
    assert total == budget == sum(costs.values())
    early = {k for k, v in first.items() if v <= budget / 4}
    late = {k for k, v in when.items() if v[-1] > budget * 0.75}
    no_care = [e for e in evidence.history if e[5] != "care"]
    return dict(
        steps=total,
        lives=len(ds),
        deaths=deaths,
        alive=(total - deaths) / len(ds),
        stocked=stocked,
        visited=visits,
        costs=dict(costs),
        attempts=dict(attempts),
        counts=dict(counts),
        registrations=len(registered),
        first=first,
        qualified={k: v[0] for k, v in registered.items()},
        reused=len(first),
        early=len(early),
        late=len(late),
        kept=len(early & late),
        retention=len(early & late) / len(early) if early else None,
        autonomous_auc=b_score(no_care, panel, budget)["auc"],
        **b_score(evidence.history, panel, budget),
    )


def audit(root, stage, i):
    out = {"A": {}, "B": {}}
    maps = {}
    for g in out:
        held = panels(root, stage, i, g)
        for p in held:
            ident = (g + "p", p["rep"] if g == "A" else p["j"])
            assert maps.setdefault(ident, p["map_sha"]) == p["map_sha"]
        for idx, gg, a in tasks(stage):
            if i != idx or gg != g or a == "panel":
                continue
            docs = list(traces(root, stage, i, g, a))
            for d in docs:
                assert maps.setdefault((g, d["j"]), d["map_sha"]) == d["map_sha"]
            if g == "A":
                assert len(docs) == GROUPS[stage][1]
                out[g][a] = acquisition(docs, held, a)
            else:
                out[g][a] = exploration(docs, held, GROUPS[stage][2])
    assert len(maps) == len(set(maps.values()))
    out["maps"] = list(maps.values())
    return out


def publish(path, doc):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("x") as f:
        json.dump(doc, f, allow_nan=False, ensure_ascii=False, indent=1)
    if path.exists():
        assert load(path) == doc
    else:
        os.link(tmp, path)
    tmp.unlink()


def gate(rows):
    core = [r["B"]["kecrl"] for r in rows]
    bare = [r["B"]["bare"] for r in rows]
    data = dict(
        with_care=mean(x["alive"] for x in core),
        without=mean(x["alive"] for x in bare),
        fractions=[1 - x["costs"].get("care", 0) / x["steps"] for x in core],
        families=sorted(set().union(*(x["attempts"] for x in core))),
        registered=sum(x["registrations"] for x in core),
        reused=sum(x["reused"] for x in core),
    )
    data["pass"] = bool(
        data["with_care"] >= data["without"]
        and min(data["fractions"]) > 0.5
        and max(data["fractions"]) < 1
        and len(data["families"]) >= 2
        and data["reused"] > 0
    )
    return data


def contrast(values):
    a = np.array(values)
    n = len(a)
    obs = float(a.mean())
    rng = np.random.default_rng(230041)
    lo, hi = np.quantile(rng.choice(a, (20000, n)).mean(1), [0.025, 0.975])
    result = dict(
        mean=obs,
        lo=float(lo),
        hi=float(hi),
        wins=int(sum(a > 1e-12)),
        ties=int(sum(abs(a) <= 1e-12)),
    )
    if n <= 16:
        null = np.zeros(1)
        for x in a:
            null = np.concatenate([null + x, null - x])
        result["p"] = float(np.mean(null >= sum(a) - 1e-12))
    return result


def summary(root, stage):
    docs = [load(root / stage / f"audit-{i}.json") for i in range(GROUPS[stage][0])]
    maps = [x for d in docs for x in d["maps"]]
    assert len(maps) == len(set(maps))
    report = {"maps": len(maps), "stage": stage, "n": len(docs)}
    if stage == "pilot":
        report["gate"] = gate(docs)
    for group in ("A", "B"):
        report[group] = {}
        for name in docs[0][group]:
            seq = [d[group][name] for d in docs]
            stats = {
                k: mean(r[k] for r in seq if r[k] is not None)
                for k in seq[0]
                if any(isinstance(r[k], (float, int)) for r in seq)
            }
            stats["curve"] = [mean(x) for x in zip(*(r["curve"] for r in seq))]
            stats["eligible_roots"] = sum(r["early"] > 0 for r in seq)
            stats["old_roots"] = sum(r["old"] > 0 for r in seq)
            if group == "A":
                stats["first_count"] = {
                    k: sum(r["first"][k] is not None for r in seq)
                    for k in seq[0]["first"]
                }
                stats["a2"] = {
                    k: mean(mean(r["a2"][k].values()) for r in seq)
                    for k in ("frequency", "age", "local")
                }
                stats["a2_cases"] = {
                    k: mean(r["a2"]["local"][k] for r in seq)
                    for k in seq[0]["a2"]["local"]
                }
            else:
                stats["costs"] = {
                    k: mean(r["costs"].get(k, 0) for r in seq)
                    for k in sorted(set().union(*(r["costs"] for r in seq)))
                }
                stats["shared"] = mean(r["costs"].get("care", 0) for r in seq)
                stats["practice"] = mean(r["costs"].get("practice", 0) for r in seq)
            report[group][name] = stats
    if stage == "batch":
        contrasts = {
            a: contrast([r["B"][a]["auc"] - r["B"]["kecrl"]["auc"] for r in docs])
            for a in report["B"]
            if a != "kecrl"
        }
        first, second = sorted(("eer", "reuse"), key=lambda a: contrasts[a]["p"])
        contrasts[first]["holm"] = min(1.0, 2 * contrasts[first]["p"])
        contrasts[second]["holm"] = max(
            contrasts[second]["p"], contrasts[first]["holm"]
        )
        report["contrasts"] = contrasts
        report["acquisition"] = {
            a: contrast(
                [r["A"]["context"]["coverage"] - r["A"][a]["coverage"] for r in docs]
            )
            for a in report["A"]
            if a != "context"
        }
    costs = {}
    for mode in ("run", "repeat"):
        jobs = [
            load(root / stage / f"{i}-{g}-{a}" / (mode + ".json"))
            for i, g, a in tasks(stage)
        ]
        costs[mode] = dict(
            cpu=sum(job["cpu"] for job in jobs),
            steps=sum(x[2] for job in jobs for x in job["rows"]),
            start=min(j["start"] for j in jobs),
            finish=max(j["start"] + j["elapsed"] for j in jobs),
        )
    report["cost"] = costs
    publish(root / stage / "summary.json", report)
    if stage == "pilot":
        print(report["gate"])
        assert report["gate"]["pass"]


if __name__ == "__main__":
    assert __debug__
    folder = Path(sys.argv[1])
    stage = sys.argv[2]
    if sys.argv[3] == "summary":
        summary(folder, stage)
    else:
        i = int(sys.argv[3])
        publish(folder / stage / f"audit-{i}.json", audit(folder, stage, i))
        print("AUDIT", stage, i)
