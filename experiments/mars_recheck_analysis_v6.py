"""Paired as-of replay. No environment needed. Only the scorer sees potential outcomes."""

from collections import defaultdict, Counter
from hashlib import sha256
import json, sys
from pathlib import Path
from experiments.mars_evolve_analysis_v5 import audit, read
from experiments.mars_recheck_policy_v6 import NAMES, Outcome, Selector


def audit_train(stream, roles, data, ck):
    q = [[0.0] * 4 for _ in range(6)]
    costs = Counter()
    for i in range(65):
        if i in (0, 4, 16, 64):
            file = ck / f"{stream}-{i}.json"
            assert sha256(file.read_bytes()).hexdigest() == data["saves"][str(i)]
            assert q == read(file)
        if i == 64:
            break
        rec = data["training"][i]
        item = roles["train"][i]
        audit(rec, item)
        offset = int(item["mine"])
        costs["training"] += len(rec["actions"])
        assert len(rec["actions"]) == len(rec["states"]) + offset
        state = 3 if offset else 1
        for j, z in enumerate(rec["states"]):
            assert state == z
            k = offset + j
            a = ("noop", "do", "place_stone", "make_wood_pickaxe").index(
                rec["actions"][k]
            )
            wood, stone, _, _ = rec["inventory"][k]
            if a == 2 and state in (1, 3):
                state = 4 + int(stone > 0)
            elif a == 1 and state >= 4:
                state = 2 + int(stone > 0)
            cont = 0 if wood or j == 3 else max(q[state])
            q[z][a] += 0.3 * (wood - 0.02 + 0.9 * cont - q[z][a])
            costs["updates"] += 1
    arrivals = []
    for x, item in zip(data["check"], roles["check"], strict=True):
        audit(x, item)
        won = bool(x["inventory"][-1][0])
        assert won == (x["reason"] == "wood")
        arrivals.append(len(x["actions"]) if won else None)
        costs["check"] += len(x["actions"])
    assert len(arrivals) == 32 and data["approved"] == (
        sum(bool(t) for t in arrivals) >= 16
    )
    for key in ("old", "C"):
        rows = data["qual"][key]
        assert len(rows) == 24 and sum(x["success"] for x in rows) >= 18
        for x, item in zip(rows, roles["qual"], strict=True):
            audit(x, item)
            costs["qual"] += len(x["actions"])
    return costs, arrivals


def branch(route, learner, dry, active):
    kind = "one"
    if dry and route == learner:
        kind = "trained" if active else "old"
    return route + "_" + kind


def validate(roles, approved, records):
    counter = Counter()
    for i, (item, cell) in enumerate(zip(roles["flow"], records, strict=True)):
        forms = ["one"]
        if not item["given"]:
            forms += ["old"]
            if i >= 72 and approved:
                forms += ["trained"]
        assert set(cell) == {r + "_" + f for r in "BC" for f in forms}
        assert len({rec["initial"] for rec in cell.values()}) == 1
        for key, rec in cell.items():
            audit(rec, item)
            counter["native_steps"] += len(rec["actions"])
            counter["native_records"] += 1
            if rec["success"]:
                assert rec["actions"][-1] == "do" and rec["inventory"][-1][2:] == [1, 1]
        if "trained" in forms:
            for route in "BC":
                key = route + str(len(item["trees"]))
                a = cell[route + "_trained"]
                counter[key + "_n"] += 1
                counter[key + "_wins"] += int(a["success"])
                counter[key + "_wood"] += int(any(stock[0] for stock in a["inventory"]))
    return counter


def replay(name, stream, roles, rows, learner, live, approved, arrivals, flip=0):
    policy = Selector(name, 7100000 + 10000 * int(stream))
    changed = approved and live
    c = Counter()
    history = []
    for i, (item, cell) in enumerate(zip(roles["flow"], rows, strict=True)):
        if i == 72:
            policy.practice(changed, arrivals)
        context = len(item["trees"]), item["given"]
        dry = not context[1]
        a, forced = policy.choose(context)
        route = "BC"[a ^ roles["bit"] ^ flip]
        key = branch(route, learner, dry, changed and i >= 72)
        rec = cell[key]
        cost = len(rec["actions"])
        hit = int(rec["success"])
        policy.feedback(Outcome(bool(hit), cost, dry and route == learner))
        history.append([a, int(forced), hit, cost])
        c["total"] += hit
        c["steps"] += cost
        c["failure_steps"] += cost * (1 - hit)
        c["forced"] += int(forced)
        c["forced_steps"] += cost * int(forced)
        if i >= 72:
            c["post"] += hit
            if dry:
                c["dry"] += hit
                c["dry_steps"] += cost
                c[("open", "front", "side")[context[0]]] += hit
                c["chosen_new"] += int(route == learner)
            else:
                c["supplied"] += hit
        else:
            c["pre"] += hit
    return c, history


def paired(roots, which, baseline):
    diffs = [
        (x[which + "/select"]["dry"] - x[which + "/" + baseline]["dry"]) / 4
        for x in roots.values()
    ]
    # Each root pools two assignments times two independent practice replicates.
    return dict(
        differences=diffs,
        mean=sum(diffs) / 8,
        positive=sum(d > 0 for d in diffs),
        negative=sum(d < 0 for d in diffs),
        leave_one=[(sum(diffs) - d) / 7 for d in diffs],
    )


def analyze(dev, ck):
    ids = read(dev / "ids.json")
    tr = read(dev / "train.json")
    assert set(ids) == set(tr) == set(map(str, range(5111, 5127)))
    physical = Counter()
    totals = defaultdict(Counter)
    roots = defaultdict(lambda: defaultdict(Counter))
    traces = {}
    predictions = defaultdict(list)
    seen = set()
    for k, roles in ids.items():
        for group, n in [("train", 64), ("qual", 24), ("check", 32), ("flow", 216)]:
            assert len(roles[group]) == n
            for item in roles[group]:
                assert item["seed"] not in seen
                seen.add(item["seed"])
        d = tr[k]
        cost, arrivals = audit_train(k, roles, d, ck)
        physical.update(cost)
        rows = read(dev / f"flow-{k}.json")
        physical.update(validate(roles, d["approved"], rows))
        traces[k] = {}
        for learner in "BC":
            for live in (True, False):
                phase = "release" if live else "stable"
                for name in NAMES:
                    for flip in (0, 1):
                        summary, hist = replay(
                            name,
                            k,
                            roles,
                            rows,
                            learner,
                            live,
                            d["approved"],
                            arrivals,
                            flip,
                        )
                        if not flip:
                            traces[k][phase + "/" + learner + "/" + name] = hist
                            totals[phase + learner + "/" + name].update(summary)
                            roots[roles["root"]][phase + "/" + name].update(summary)
                        totals[("swap_" if flip else "") + phase + "/" + name].update(
                            summary
                        )
                if live and d["approved"]:
                    for g in range(3):
                        tail = [
                            r[learner + "_one"]
                            for item, r in zip(roles["flow"][:72], rows[:72])
                            if item["given"] and len(item["trees"]) == g
                        ]
                        outcomes = [
                            r[learner + "_trained"]["success"]
                            for item, r in zip(roles["flow"][72:], rows[72:])
                            if not item["given"] and len(item["trees"]) == g
                        ]
                        pred = sum(
                            x["success"]
                            and a is not None
                            and a + len(x["actions"]) <= 9
                            for a in arrivals
                            for x in tail
                        ) / (len(arrivals) * len(tail))
                        predictions[learner + str(g)].append(
                            [pred, sum(outcomes) / len(outcomes)]
                        )
    assert len(roots) == 8
    diffs = {b: paired(roots, "release", b) for b in NAMES}
    return (
        dict(
            totals=totals,
            physical=physical,
            roots=roots,
            diffs=diffs,
            predictions=predictions,
        ),
        traces,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    result = analyze(*map(Path, sys.argv[1:3]))
    for fn, obj in zip(sys.argv[3:], result, strict=True):
        file = Path(fn)
        if file.exists():
            assert read(file) == obj
        else:
            with file.open("x") as f:
                json.dump(obj, f, sort_keys=True)
