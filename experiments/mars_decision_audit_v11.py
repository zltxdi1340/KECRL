"""Read-only verification of Mars decisions, then score paired potential outcomes."""

import json, sys, random
from collections import Counter
from hashlib import sha256
from math import isclose, log2, fsum
from pathlib import Path

from src.capabilities import Capability
from src.environments.mars_schema_v10 import MATERIALS, MOVES, INPUTS, goal
from src.knowledge.contracts import KnowledgeEvidence
from experiments.mars_decision_v11 import ROLES, HISTORIES, evidence_graph

H = log2(3) - 2 / 3
ANCHOR = {p.key: True for p in INPUTS}


def read(path):
    return json.loads(path.read_bytes())


def identify(seed, target, order):
    coords = ((-1, -1), (-1, 1), (1, 0))
    key = str(coords[(MATERIALS.index(target) - seed // 4) % 3])
    x, y = MOVES[order[key][0]]
    for _ in range(seed % 4):
        x, y = -y, x
    return key, next(a for a, v in MOVES.items() if v == (x, y))


def lost(seed, step):
    # The axial landmark blocks a move into it. Other directions miss one landmark.
    x, y = MOVES[step["action"]]
    for _ in range(seed % 4):
        x, y = y, -x
    index = {(1, 0): None, (-1, 0): 2, (0, -1): 1, (0, 1): 0}[x, y]
    assert all(
        step["inventory"][p.subject] == 1
        for p in INPUTS
        if p.name == "inventory_at_least"
    )
    return None if index is None else MATERIALS[(index + seed // 4) % 3]


def verify_training(run, t, spi, start, old=False):
    assert run["start"] == start and run["spi"] == spi["spi_id"]
    rng = random.Random(start)
    order = {str(c): rng.sample(list(MOVES), 4) for c in ((1, 0), (-1, -1), (-1, 1))}
    hits = {}
    for stage, indices in [
        ("pre", [] if old else list(range(12))),
        (
            "practice",
            [12 + i + 4 * j for i in range(3 if old else 2) for j in range(3)],
        ),
        ("checks", list(range(24, 36))),
    ]:
        assert len(run[stage]) == len(indices)
        hits[stage] = 0
        for index, row in zip(indices, run[stage]):
            seed = start + index
            key, act = identify(seed, t, order)
            assert (row["seed"], row["context"], row["step"]["action"]) == (
                seed,
                key,
                act,
            )
            removed = lost(seed, row["step"])
            expected = (
                ANCHOR
                if removed is None
                else {**ANCHOR, Capability("nearby", removed).key: False}
            )
            assert row["observed"] == expected and row["hit"] is (removed == t)
            hits[stage] += int(row["hit"])
            if stage == "practice" and not row["hit"]:
                order[key] = order[key][1:] + order[key][:1]
    assert run["order"] == order
    ok = hits["checks"] == 12
    m = run["module"]
    assert (m is not None) == ok
    if ok:
        assert (
            m["spi_id"] == spi["spi_id"]
            and m["implementation_contract"] == spi["implementation_contract"]
        )
        assert (
            m["policy_ref"]
            == sha256(json.dumps(order, sort_keys=True).encode()).hexdigest()
        )
        assert m["experience_summary"] == {"samples": 12, "successes": 12}
    return int(ok), (hits["checks"] - hits["pre"]) / 12


def check_pair(p, t, a, seed, order=None):
    assert (p["seed"], p["target"], p["action"]) == (seed, t, a)
    (base,) = p["control_steps"]
    move = p["trial_steps"][0]
    key = Capability("nearby", t).key
    if order:
        assert move["action"] == identify(seed, t, order)[1]
    assert (
        base["action"] == a
        and base["inventory"][a[5:]] == 1
        and move["inventory"][a[5:]] == 0
    )
    assert p["control"]["before_state"] == ANCHOR and p["control"]["after_state"] == {
        goal(a).key: True
    }
    assert p["control"]["intervention_metadata"]["base_id"] == f"{seed}/{a}"
    valid = lost(seed, move) == t
    assert (p["trial"] is not None) == valid and len(p["trial_steps"]) == 1 + int(valid)
    if valid:
        b = p["trial_steps"][1]
        assert b["action"] == a and p["trial"]["after_state"] == {
            goal(a).key: b["inventory"][a[5:]] > 0
        }
        assert p["trial"]["before_state"] == p["observed"] == {**ANCHOR, key: False}
        assert p["trial"]["intervention_metadata"] == dict(
            p["control"]["intervention_metadata"], removed=key
        )
    return valid


def entropy(q):
    return -fsum(p * log2(p) for p in q.graph.belief.mass if p)


def verify_gains(refs, history, branches, options):
    gains = {t: 0.0 for t in options}
    actual = Counter()
    for a, ref in refs.items():
        q = evidence_graph(a, ref, history)
        demands = list(q.demands())
        assert sum(d.change.name == "inventory_at_least" for d in demands) == 6
        for d in demands:
            t = d.change.subject
            if d.change.name != "nearby":
                continue
            assert a in dict(options[t]["questions"])
            actual[t] += 1
            probe = branches[t]["probes"].get(a)
            if not probe or not probe["trial"]:
                continue
            before = entropy(q)
            assert q.update(
                d,
                KnowledgeEvidence(**probe["control"]),
                KnowledgeEvidence(**probe["trial"]),
            )
            gain = before - entropy(q)
            assert isclose(gain, H, abs_tol=1e-10)
            gains[t] += gain
    assert dict(actual) == {t: len(v["questions"]) for t, v in options.items()}
    return gains


def pick(bids, price, weight):
    values = {
        t: b["expected_bits"] + weight * b["delta"] - price * b["expected_steps"]
        for t, b in bids.items()
    }
    return min(
        (t for t, b in bids.items() if values[t] > 0 and b["cap"] <= 36),
        key=lambda t: (-values[t], bids[t]["expected_steps"], bids[t]["spi"]),
        default=None,
    )


def check_bid(bid, entry, old, stats):
    n = len(entry["questions"])
    prob, delta = (1.0, 0.0) if old else stats
    fixed = 0 if old else 18
    cost = fixed + 3 * n * prob
    assert bid["cap"] == fixed + 3 * n and bid["spi"] == entry["spi"]
    assert bid["mode"] == ("reuse" if old else "develop")
    for k, x in dict(
        q=prob,
        delta=delta,
        expected_bits=prob * n * H,
        expected_steps=cost,
        value=prob * n * H + 0.4 * delta - 0.045 * cost,
    ).items():
        assert isclose(bid[k], x, abs_tol=1e-10)


def realize(t, old, options, branches, gains, future):
    if t is None:
        return dict(steps=0, bits=0.0, pairs=0, delta=0.0, value=0.0, passed=None)
    delta = 0 if old == t else future[t][1]
    steps = 0 if old == t else 18
    pairs = 0
    for a, _ in options[t]["questions"]:
        p = branches[t]["probes"].get(a)
        if p:
            steps += 1 + len(p["trial_steps"])
            pairs += int(p["trial"] is not None)
    assert steps <= 36 and isclose(gains[t], pairs * H, abs_tol=1e-9)
    return dict(
        steps=steps,
        bits=gains[t],
        pairs=pairs,
        delta=delta,
        value=gains[t] + 0.4 * delta - 0.045 * steps,
        passed=None if old == t else future[t][0],
    )


def aggregate(rows):
    return {
        k: round(fsum(x[k] for x in rows), 8)
        for k in ("steps", "pairs", "bits", "delta", "value")
    }


def verify(folder):
    folder = Path(folder)
    c, e = folder / "choice", folder / "execution"
    cr, er = read(c / "runtime.json"), read(e / "runtime.json")
    assert sha256((c / "records.json").read_bytes()).hexdigest() == er["source"]
    assert (c / cr["world"] / "world.yaml").read_bytes() == (
        e / er["world"] / "world.yaml"
    ).read_bytes()
    data, res = read(c / "records.json"), read(e / "records.json")
    actions = cr["actions"]
    assert actions == er["actions"] and len(set(actions)) == 6
    assert len(data["panels"]) == 2 and len(data["roots"]) == len(res) == 12
    spis = data["spis"]
    assert {t: s["parameter_binding"]["goal"] for t, s in spis.items()} == {
        t: Capability("nearby", t).fact(False) for t in MATERIALS
    }
    panels = []
    for j, panel in enumerate(data["panels"]):
        stats = {}
        for i, t in enumerate(MATERIALS):
            assert len(panel[t]) == 8
            runs = [
                verify_training(
                    run, t, spis[t], 995010000 + 10000 * j + 1000 * i + 60 * k
                )
                for k, run in enumerate(panel[t])
            ]
            stats[t] = (
                (1 + sum(x for x, _ in runs)) / 10,
                fsum(y for _, y in runs) / 8,
            )
        panels.append(stats)
    rows = []
    actual = Counter()
    sensitivity = {
        f"{p}/{w}": Counter() for p in (0.03, 0.045, 0.06) for w in (0, 0.4, 0.8)
    }
    switches = Counter()
    for r, (root, branches) in enumerate(zip(data["roots"], res)):
        roles = ROLES[r]
        old = roles[0]
        start = 995100000 + 1000 * r
        assert (
            tuple(root["roles"]) == roles
            and len(root["archive"]) == 36
            and len(root["rows"]) == 8
        )
        assert verify_training(root["old"], old, spis[old], start, True)[0]
        for i, p in enumerate(root["archive"]):
            assert check_pair(
                p, MATERIALS[i % 18 // 6], actions[i % 6], start + 100 + i
            )
        for j, a in enumerate(actions):
            ref = root["refs"][a]
            assert ref["intervention_metadata"]["base_id"] == f"{start+200+j}/{a}"
            assert (
                ref["after_state"] == {goal(a).key: True}
                and ref["before_state"] == ANCHOR
            )
        future = {}
        for i, t in enumerate(MATERIALS):
            branch = branches[t]
            base = 995200000 + 1000 * r + 100 * i
            run = branch["learning"]
            assert (run is None) == (t == old)
            if t != old:
                future[t] = verify_training(run, t, spis[t], base)
                actual["qualified"] += future[t][0]
            else:
                run = root["old"]
            assert set(branch["probes"]) == (set(actions) if run["module"] else set())
            for a, p in branch["probes"].items():
                check_pair(p, t, a, base + 60 + actions.index(a), run["order"])
                actual["probe_steps"] += 1 + len(p["trial_steps"])
        for j, row in enumerate(root["rows"]):
            ids = row["ids"]
            assert len(ids) == len(set(ids)) == 18 and min(ids) >= 0 and max(ids) < 36
            history = [root["archive"][i] for i in ids]
            options = row["options"]
            assert row["pending"] == 36 and len(row["choices"]) == 2
            for i, t in enumerate(roles):
                unresolved = set(actions) - {
                    p["action"] for p in history if p["target"] == t
                }
                assert len(unresolved) == HISTORIES[j][i] and bool(unresolved) == (
                    t in options
                )
                if t in options:
                    entry = options[t]
                    assert entry["module"] == (
                        root["old"]["module"]["module_id"] if t == old else None
                    )
                    assert entry["spi"] == spis[t]["spi_id"]
                    assert set(dict(entry["questions"])) == unresolved and all(
                        isclose(b, H) for a, b in entry["questions"]
                    )
            gains = verify_gains(root["refs"], history, branches, options)
            outcomes = {
                t: realize(t, old, options, branches, gains, future)
                for t in [None, *options]
            }
            for k, candidate in enumerate(row["choices"]):
                bids = candidate["bids"]
                assert set(bids) == set(options)
                for t, b in bids.items():
                    check_bid(b, options[t], t == old, panels[k][t])
                selected = pick(bids, 0.045, 0.4)
                assert selected == candidate["target"] and candidate["mode"] == (
                    bids[selected]["mode"] if selected else "pause"
                )
                for setting, count in sensitivity.items():
                    alt = pick(bids, *map(float, setting.split("/")))
                    count[bids[alt]["mode"] if alt else "pause"] += 1
                    if alt != selected:
                        count["changed"] += 1
                rows.append(
                    dict(
                        root=r,
                        case=j,
                        panel=k,
                        mode=candidate["mode"],
                        target=selected,
                        chosen=outcomes[selected],
                        reuse=outcomes.get(old, outcomes[None]),
                        best=max(x["value"] for x in outcomes.values()),
                    )
                )
            x, y = row["choices"]
            for attr in ("mode", "target"):
                switches["panel_" + attr] += int(x[attr] != y[attr])
            if j:
                for k, b in enumerate(row["choices"]):
                    a = root["rows"][0]["choices"][k]
                    switches[f"reuse_to_develop_{j}"] += int(
                        a["mode"] == "reuse" and b["mode"] == "develop"
                    )
    assert cr["steps"] == 1 + 48 * 30 + 12 * (21 + 36 * 3 + 6)
    assert er["steps"] == 24 * 30 + actual["probe_steps"]
    dev = [x for x in rows if x["mode"] == "develop"]
    diff = [x["chosen"]["value"] - x["reuse"]["value"] for x in dev]
    summary = dict(
        panels=panels,
        counts=[
            dict(Counter(x["mode"] for x in rows if x["case"] == j)) for j in range(8)
        ],
        modes=dict(Counter(x["mode"] for x in rows)),
        changes=dict(switches),
        sensitivity=sensitivity,
        executed=dict(actual),
        steps=[cr["steps"], er["steps"]],
        qualified_decisions=sum(x["chosen"]["passed"] for x in dev),
        distinct_development=len({(x["root"], x["target"]) for x in dev}),
        distinct_passed=len(
            {(x["root"], x["target"]) for x in dev if x["chosen"]["passed"]}
        ),
        wins=sum(d > 1e-9 for d in diff),
        losses=sum(d < -1e-9 for d in diff),
        best_count=sum(
            isclose(x["best"], x["chosen"]["value"], abs_tol=1e-9) for x in rows
        ),
        chosen=aggregate([x["chosen"] for x in rows]),
        reuse=aggregate([x["reuse"] for x in rows]),
    )
    return {"summary": summary, "rows": rows}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    report = verify(sys.argv[1])
    dest = Path(sys.argv[2])
    if dest.exists():
        assert read(dest) == json.loads(json.dumps(report))
    else:
        with dest.open("x") as f:
            json.dump(report, f, sort_keys=True)
    print(json.dumps(report["summary"], indent=2))
