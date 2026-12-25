"""Fresh paired Mars B streams. Run, independent deterministic replay, then panel."""

from hashlib import sha256
from pathlib import Path
from statistics import mean
from collections import Counter
import gzip, json, os, sys, tempfile, time
from src.algorithms.mars_probe_v231 import aligned, BoundOpen, shift
from src.algorithms.mars_value_v24 import controller, ARMS
from experiments.mars_ab_v23 import (
    seed_world,
    LifeMars,
    LIMIT,
    SOURCE,
    effective,
    encode,
)
from experiments.audit_mars_ab_v23 import load, exploration, publish, contrast
from experiments.diagnose_mars_ab_v23 import exact

# number of paired roots, paid online steps, independent reps per panel item
GROUPS = {"smoke": (1, 420, 1), "batch": (16, 4200, 4)}


def seeds(stage, i, j, panel=False):
    assert 0 <= i < GROUPS[stage][0] and 0 <= j < 10000
    offset = 1000000 * list(GROUPS).index(stage) + i * 10000
    return (
        1940000000 + 10000000 * panel + offset + j,
        40000000 + offset,
        50000000 + offset + j,
    )


def cases(folder, stage, i):
    from experiments.mars_ab_v23 import PANELS
    from experiments.audit_mars_return_v18 import KEY
    from src.environments.mars_ab_v23 import response

    for rep in range(GROUPS[stage][2]):
        for n, tile in enumerate(PANELS["B"]):
            for k, op in enumerate(("move", "do")):
                j = 100 * rep + 2 * n + k
                ws = seeds(stage, i, j, True)[0]
                seed_world(ws)
                d = response(folder / str(j), ws, tile, KEY[tile][0], op)
                yield dict(j=j, rep=rep, steps=1, **d)


def execute(folder, stage, i, arm):
    agent = controller(seeds(stage, i, 0)[1], arm)
    budget = GROUPS[stage][1]
    j = 0
    while agent.steps < budget:
        ws, cs, ps = seeds(stage, i, j)
        seed_world(ws)
        life = LifeMars(folder / str(j), ws, min(LIMIT, budget - agent.steps), True)
        agent.reset(j)
        agent.rng.seed(ps)
        obs = initial = life.observation()
        records = []
        offset = agent.steps
        while not life.done:
            before = obs
            d = agent.choose(obs, min(LIMIT - life.steps, budget - agent.steps))
            events = []
            while len(events) < len(d["actions"]) or obs["sleeping"]:
                a = "noop" if obs["sleeping"] else d["actions"][len(events)]
                if d["kind"] == "probe" and a == "do" and not aligned(j, obs, d):
                    assert events
                    d["aborted"] = True
                    break
                actual = effective(obs, a)
                obs = life.act(a)
                events.append(dict(request=a, action=actual, after=obs))
                if life.done:
                    break
            result = agent.update(before, d, events)
            records.append(dict(d=d, events=events, result=result))
        assert life.steps == agent.steps - offset and agent.steps <= budget
        yield dict(
            j=j,
            seeds=[ws, cs, ps],
            steps=life.steps,
            initial=initial,
            records=records,
            map_sha=life.initial,
            offset=offset,
            evidence=agent.evidence.history,
        )
        agent.evidence.history = []
        j += 1


def job(root, stage, i, arm, mode):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert arm in (*ARMS, "panel") and mode in ("run", "repeat")
    base = root / stage / f"{i}-{arm}"
    base.mkdir(parents=True, exist_ok=True)
    marker = base / (mode + ".json")
    if marker.exists():
        return
    start = time.time()
    cpu = time.process_time()
    folder = Path(tempfile.mkdtemp(dir=base, prefix=mode + "-"))
    config = sha256(SOURCE.read_bytes()).hexdigest()
    rows = []
    old = load(base / "run.json") if mode == "repeat" else None
    stream = (
        cases(folder, stage, i) if arm == "panel" else execute(folder, stage, i, arm)
    )
    for x in stream:
        x.update(version="v24", root=i, arm=arm, stage=stage, config=config)
        raw = encode(x)
        f = str(x["j"]) + "/trace.json.gz"
        assert (
            sha256((folder / f).with_name("world.yaml").read_bytes()).hexdigest()
            == config
        )
        if old:
            data = base / old["directory"] / f
            assert gzip.decompress(data.read_bytes()) == raw
            assert (
                sha256(data.with_name("world.yaml").read_bytes()).hexdigest() == config
            )
        else:
            with (folder / f).open("xb") as w:
                w.write(gzip.compress(raw, compresslevel=1, mtime=0))
        rows.append([f, sha256(raw).hexdigest(), x["steps"]])
    assert not old or old["rows"] == rows
    publish(
        marker,
        dict(
            rows=rows,
            directory=folder.name,
            start=start,
            end=time.time(),
            cpu=time.process_time() - cpu,
        ),
    )
    print(mode, i, arm, len(rows), flush=True)


def score(root, stage, i):
    base = root / stage
    held = panel_readback(base, stage, i)
    out = {}
    maps = {}
    for arm in ARMS:
        path = base / f"{i}-{arm}"
        r = load(path / "run.json")
        assert r["rows"] == load(path / "repeat.json")["rows"]
        seq = []
        issued = aborted = 0
        for j, (f, sha, t) in enumerate(r["rows"]):
            raw = gzip.decompress((path / r["directory"] / f).read_bytes())
            assert sha256(raw).hexdigest() == sha
            d = json.loads(raw)
            assert (
                d["version"],
                d["stage"],
                d["root"],
                d["arm"],
                d["j"],
                d["steps"],
            ) == ("v24", stage, i, arm, j, t)
            assert d["seeds"] == list(seeds(stage, i, j))
            assert maps.setdefault(j, d["map_sha"]) == d["map_sha"]
            assert d["config"] == sha256(SOURCE.read_bytes()).hexdigest()
            o = d["initial"]
            for row in d["records"]:
                dec = row["d"]
                if dec["kind"] == "probe":
                    aborted += int(dec.get("aborted", False))
                for e in row["events"]:
                    if dec["kind"] == "probe" and e["request"] == "do":
                        assert aligned(j, o, dec)
                        issued += 1
                    o = e["after"]
            seq.append(d)
        budget = GROUPS[stage][1]
        if arm == "fixed":
            verify_fixed(seq, budget)
        assert set(maps.values()).isdisjoint(x["map_sha"] for x in held)
        out[arm] = dict(
            dynamics=cycles(seq),
            **exploration(seq, held, budget),
            **exact(seq, held, budget),
            issued=issued,
            aborted=aborted,
        )
    assert len(set(maps.values())) == len(maps)
    publish(base / f"audit-{i}.json", out)


def verify_fixed(seq, budget):
    """Match every choice against the original v23.1 controller, ignoring telemetry."""
    a = BoundOpen(seq[0]["seeds"][1], "kecrl")
    for x in seq:
        a.reset(x["j"])
        a.rng.seed(x["seeds"][2])
        o, t = x["initial"], 0
        for r in x["records"]:
            d = a.choose(o, min(LIMIT - t, budget - a.steps))
            assert d == {
                k: v
                for k, v in r["d"].items()
                if k not in ("values", "outside", "aborted")
            }
            assert a.update(o, d, r["events"]) == r["result"]
            t += len(r["events"])
            o = r["events"][-1]["after"]


def panel_readback(base, stage, i):
    from experiments.mars_ab_v23 import PANELS
    from experiments.audit_mars_return_v18 import KEY

    path = base / f"{i}-panel"
    r = load(path / "run.json")
    assert r["rows"] == load(path / "repeat.json")["rows"]
    assert len(r["rows"]) == 2 * len(PANELS["B"]) * GROUPS[stage][2]
    held = []
    for n, (file, digest, steps) in enumerate(r["rows"]):
        rep, k = divmod(n, 2 * len(PANELS["B"]))
        j = 100 * rep + k
        tile = PANELS["B"][k // 2]
        op = ("move", "do")[k % 2]
        raw = gzip.decompress((path / r["directory"] / file).read_bytes())
        assert sha256(raw).hexdigest() == digest
        x = json.loads(raw)
        assert (
            x["version"],
            x["stage"],
            x["root"],
            x["arm"],
            x["j"],
            x["rep"],
            x["seed"],
        ) == ("v24", stage, i, "panel", j, rep, seeds(stage, i, j, True)[0])
        assert steps == x["steps"] == len(x["events"]) == 1
        assert x["config"] == sha256(SOURCE.read_bytes()).hexdigest()
        field = KEY[tile][0] if k % 2 else "reach"
        o, z = x["initial"], x["events"][0]
        assert (
            x["tile"] == tile == o["near"][o["facing"]]
            and x["kind"] == op
            and x["field"] == field
        )
        assert x["y"] == int(
            z["inventory"][field] > o["inventory"][field]
            if k % 2
            else z["pos"] != o["pos"] and not z["dead"]
        )
        held.append(x)
    assert len({x["map_sha"] for x in held}) == len(held)
    return held


def cycles(seq):
    """Count opportunities once per decision. A fall in opportunity alone is not a pause."""
    c = Counter()
    used, paused, examples = set(), {}, {}
    for x in seq:
        t = x["offset"]
        o = x["initial"]
        discovered = {}
        for r in x["records"]:
            d = r["d"]
            for direction, tile in o["near"].items():
                discovered.setdefault((shift(tuple(o["pos"]), direction), tile), t)
            values = d.get("values", [])
            if values:
                c["offered"] += 1
                high = max(v["score"] for v in values)
                outside = d["outside"]
                if d["kind"] != "reuse" and high < outside:
                    if max(v["legacy"] for v in values) > outside:
                        c["legacy_flip"] += 1
                    flips = [
                        v for v in values if v["need"] > 0 and v["ceiling"] > outside
                    ]
                    if flips:
                        c["masked_flip"] += 1
                    for v in flips:
                        pair = v["pair"]
                        if pair in used:
                            paused.setdefault(pair, t)
                if d["kind"] == "reuse" and r["result"]["success"]:
                    (v,) = [
                        v
                        for v in values
                        if v["direction"] == d["direction"]
                        and v["pair"] == d["family"] + "/" + d["tile"]
                    ]
                    pair = v["pair"]
                    used.add(pair)
                    c["success"] += 1
                    if pair in paused:
                        stop = paused.pop(pair)
                        c["resume"] += 1
                        # Strict case: newly noticed site and the decision would lose
                        # to a non-module option without the known local questions.
                        fallback = max(
                            (w["ceiling"] * w["frontier"] if w["hidden"] else 0.0)
                            for w in values
                        )
                        if (
                            v["location"]
                            and discovered.get(
                                (tuple(v["location"]), v["question"]), -1
                            )
                            > stop
                            and high > outside > fallback
                        ):
                            c["new_question"] += 1
                            examples.setdefault(
                                pair,
                                dict(
                                    stop=stop,
                                    resume=t,
                                    tile=v["question"],
                                    map=x["j"],
                                    outside=outside,
                                    score=high,
                                    fallback=fallback,
                                ),
                            )
            t += len(r["events"])
            o = r["events"][-1]["after"]
    return dict(counts=dict(c), examples=examples)


def holm(p):
    first, second = sorted(p, key=p.get)
    return {
        first: min(1.0, 2 * p[first]),
        second: min(1.0, max(2 * p[first], p[second])),
    }


def report(root, stage):
    base = root / stage
    docs = [load(base / f"audit-{i}.json") for i in range(GROUPS[stage][0])]
    stats = {}
    for a in ARMS:
        rows = [d[a] for d in docs]
        s = stats[a] = {
            k: mean(r[k] for r in rows)
            for k in (
                "auc",
                "exact_auc",
                "deaths",
                "visited",
                "reused",
                "registrations",
                "stocked",
                "covered",
                "correct_supported",
                "autonomous_auc",
                "early",
                "kept",
                "late",
            )
        }
        s["costs"] = {
            k: mean(r["costs"].get(k, 0) for r in rows)
            for k in ("practice", "check", "reuse", "walk", "probe", "care", "wait")
        }
        s["diff"] = contrast([d[a]["auc"] - d["joint"]["auc"] for d in docs])
        s["terminal"] = mean(r["curve"][-1] for r in rows)
        if a in ("joint", "use"):
            s["counts"] = {
                k: [r["dynamics"]["counts"].get(k, 0) for r in rows]
                for k in (
                    "offered",
                    "success",
                    "masked_flip",
                    "legacy_flip",
                    "resume",
                    "new_question",
                )
            }
    if stage == "batch":
        adjusted = holm({a: stats[a]["diff"]["p"] for a in ("reuse", "eer")})
        stats["gate"] = dict(
            holm=adjusted,
            passed=all(
                p <= 0.05 and stats[a]["diff"]["mean"] >= 0.005
                for a, p in adjusted.items()
            ),
        )
    publish(base / "summary.json", stats)
    print("VERIFIED", stage, len(docs), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p, s, m = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    if m == "score":
        score(p, s, int(sys.argv[4]))
    elif m == "report":
        report(p, s)
    else:
        job(p, s, int(sys.argv[4]), sys.argv[5], m)
