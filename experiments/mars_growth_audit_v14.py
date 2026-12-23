"""Replay the cold-start stream from observations and score locked predictive cubes."""

from collections import Counter, defaultdict
from hashlib import sha256
from statistics import mean, stdev
from pathlib import Path
from math import log2
import json, sys
import numpy as np
from src.environments.mars_schema_v10 import goal, layout, movement
from src.skills.mars_workshop_v14 import Placement, Position
from experiments.mars_growth_v14 import (
    KEY,
    ACTIONS,
    ARMS,
    ROOTS,
    TARGETS,
    MATERIALS,
    SCOPE,
    CAP,
    base,
    digest,
    rank,
    STATE,
    schedule,
    dump,
)


def index(s):
    return sum(1 << i for i, t in enumerate(KEY) if t not in s)


ALL = np.arange(512)
ANS = (ALL[:, None] & ALL[None, :]) == ALL[None, :]
PRIOR = np.array([0.5 ** int(j).bit_count() for j in ALL])


def check(v, a, s, seed):
    row = v["row"]
    assert v["seed"] == seed and len(v["log"]) == 1 and v["log"][0]["action"] == a
    assert (
        row["environment_scope"] == {"scope": SCOPE}
        and row["evidence_validity"] == "valid"
    )
    assert row["before_state"] == {k: t not in s for t, k in KEY.items()}
    assert row["intervention_metadata"]["base_id"] == f"{seed}/{a}"
    assert row["intervention_metadata"]["removed"] == (
        KEY[s[0]] if len(s) == 1 and row["public_observation"]["steps"] == 2 else None
    )
    y = v["log"][0]["inventory"][a[5:]] > 0
    assert row["after_state"] == {goal(a).key: y}
    return y


def replay(v, t, pol):
    seed = v["seed"]
    tiles = layout(4 * (seed // 3 % 3) + (0, 2, 3)[seed % 3])
    cells = {
        (i, j): tiles.get((i, j), "grass")
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        if i or j
    }
    if pol is None:
        ctx, act = "script", movement(cells, {p: p.subject != t for p in STATE})
    else:
        ctx, act = pol.choose(cells, t)
    assert v["context"] == ctx and v["action"] == v["step"]["action"] == act
    inv = v["step"]["inventory"]
    x, y = dict(
        move_up=(0, -1), move_down=(0, 1), move_left=(-1, 0), move_right=(1, 0)
    ).get(act, (0, 0))
    if (x, y) in tiles:
        x, y = 0, 0
    missing = [p for (a, b), p in tiles.items() if max(abs(x - a), abs(y - b)) > 1]
    missing += [t for t in KEY if t not in MATERIALS and not inv[t]]
    assert sorted(missing) == v["missing"] and v["hit"] == (v["missing"] == [t])
    return v["hit"]


def audit_arm(r, arm, waves, public, exam, answers):
    used = set()

    def add(seed):
        assert seed not in used and base(r) <= seed < base(r) + 100000
        used.add(seed)

    weights = {}
    pols = {}
    hist = defaultdict(list)
    modules = set()
    counts = Counter()
    results = []
    turn = 0
    assert len(waves) == 3
    for i, w in enumerate(waves):
        fresh = public["order"][2 * i : 2 * i + 2]
        assert set(w["incoming"]) == set(fresh)
        for a in fresh:
            weights[a] = PRIOR.copy()
            for j, (v, s) in enumerate(
                zip(w["incoming"][a], public["exposure"][a], strict=True)
            ):
                seed = base(r) + 100 * ACTIONS.index(a) + j
                add(seed)
                hit = check(v, a, s, seed)
                assert j or hit
                weights[a] *= ANS[index(s)] == hit
        paid = 6
        for z in w["decisions"]:
            assert z["turn"] == turn and z["left"] == CAP - paid
            opts = z["options"]
            t, bids = rank(arm, opts, CAP - paid, base(r), turn)
            turn += 1
            assert z["target"] == t and z["bids"] == bids
            for key, o in opts.items():
                assert o["reuse"] == (key in modules) and hist[key] == o["hist"]
                assert w["specs"][key]["spi_id"] == o["spi"]
                for a, v in o["questions"].items():
                    p = weights[a] / weights[a].sum()
                    b = p @ ANS[index([key])]
                    assert (
                        0 < b < 1
                        and abs(v["bits"] + b * log2(b) + (1 - b) * log2(1 - b)) < 1e-10
                    )
            if not t:
                assert z["paid"] == 0 and not z["probes"] and z is w["decisions"][-1]
                counts["stops"] += 1
                continue
            offset = base(r) + 9000 * (1 + TARGETS.index(t))
            cost = 0
            if t not in modules:
                script = arm == "script" and t in MATERIALS
                assert opts[t]["script"] == script
                run = z["run"]
                start = offset + 90 * len(hist[t])
                if t not in pols:
                    pols[t] = (
                        None
                        if script
                        else (Position if t in MATERIALS else Placement)(offset)
                    )
                pol = pols[t]
                assert (
                    len(run["practice"]) == (0 if script else 4)
                    and len(run["checks"]) == 12
                )
                for j, v in enumerate(run["practice"]):
                    assert v["seed"] == start + 3 * j + j % 3
                    add(v["seed"])
                    pol.update(v["context"], replay(v, t, pol))
                hits = 0
                for j, v in enumerate(run["checks"]):
                    assert v["seed"] == start + 18 + j
                    add(v["seed"])
                    hits += replay(v, t, pol)
                assert hits == run["hits"] and (hits == 12) == bool(run["module"])
                assert run["order"] == (pol.order if pol else None)
                hist[t].append(hits)
                counts["attempts"] += 1
                counts["fail"] += int(hits < 12)
                if hits == 12:
                    mod = run["module"]
                    assert mod["spi_id"] == opts[t]["spi"] and mod["policy_ref"] == (
                        digest(pol.order) if pol else "visible_v10"
                    )
                    modules.add(t)
                cost += len(run["practice"]) + 12
            else:
                counts["reuse"] += 1
                assert "run" not in z
            assert set(z["probes"]) == (
                set(opts[t]["questions"]) if t in modules else set()
            )
            for a, v in z["probes"].items():
                seed = offset + 4500 + 100 * ACTIONS.index(a)
                add(seed)
                assert check(v["control"], a, [], seed)
                assert v["move"]["seed"] == seed and v["move"]["step"] == v["steps"][0]
                ok = replay(v["move"], t, pols[t])
                assert ok == (v["trial"] is not None)
                if ok:
                    y = check(
                        dict(row=v["trial"], seed=seed, log=v["steps"][1:]),
                        a,
                        [t],
                        seed,
                    )
                    weights[a] *= ANS[index([t])] == y
                    counts["pairs"] += 1
                cost += 1 + len(v["steps"])
            assert cost == z["paid"] <= bids[t]["cap"]
            paid += cost
        assert paid == w["steps"] <= CAP and sorted(modules) == w["modules"]
        assert set(weights) == set(w["predictions"])
        counts["steps"] += paid
        row = dict(
            counts,
            modules=len(modules),
            moves=len(modules & set(MATERIALS)),
            placements=len(modules - set(MATERIALS)),
            specs=len(w["specs"]),
        )
        scores = {}
        for a, wt in weights.items():
            assert wt.sum() > 0
            preds = np.asarray(w["predictions"][a])
            assert np.allclose(ANS @ (wt / wt.sum()), preds, rtol=0, atol=1e-10)
            if answers:
                ids = [index(s) for s in exam[a]]
                assert np.any(
                    (wt > 0) & np.all(ANS[ids] == answers[a][:, None], axis=0)
                )
                scores[a] = float(np.mean((preds[ids] - answers[a]) ** 2))
        if answers:
            row.update(
                loss=mean(scores.values()),
                first=mean(scores[a] for a in public["order"][:2]),
            )
        results.append(row)
    return results


def summarize(roots):
    summary = {}
    for arm in ARMS:
        waves = [root[arm] for root in roots]
        diffs = [
            mean(v["loss"] for v in w) - mean(v["loss"] for v in root["main"])
            for root, w in zip(roots, waves)
        ]
        summary[arm] = dict(
            loss=mean(v["loss"] for w in waves for v in w),
            diff=mean(diffs),
            sd=stdev(diffs),
            wins=sum(z > 1e-12 for z in diffs),
            losses=sum(z < -1e-12 for z in diffs),
            both=sum(bool(w[-1]["moves"] and w[-1]["placements"]) for w in waves),
            avg=[
                {
                    k: mean(w[i].get(k, 0) for w in waves)
                    for k in (
                        "loss",
                        "first",
                        "steps",
                        "modules",
                        "moves",
                        "placements",
                        "specs",
                        "reuse",
                        "attempts",
                        "fail",
                        "pairs",
                    )
                }
                for i in range(3)
            ],
        )
    return summary


def main(root, log, mode):
    assert __debug__ and mode in ("precheck", "audit")
    final = mode == "audit"
    for m in ["before", "analysis", "split", "learn"] + (
        ["precheck", "labels"] if final else []
    ):
        for line in (log / (m + ".sha256")).read_text().splitlines():
            h, path = line.split(maxsplit=1)
            assert sha256(Path(path).read_bytes()).hexdigest() == h

    def read(path):
        return json.loads((root / path).read_bytes())

    public, exam = read("public.json"), read("exam.json")
    assert len(exam) == len(public) == ROOTS
    result = []
    total = positive = 0
    for r in range(ROOTS):
        p, e = public[r], exam[r]
        assert (p, e) == schedule(r)
        for a, states in e.items():
            ids = {index(s) for s in states + p["ref"][a]}
            assert (
                len(ids) == 32
                and not ids & {index(s) for s in p["exposure"][a]}
                and all(len(s) >= 2 for s in states)
            )
        x = read(f"learn/{r}/records.json")
        assert x["r"] == r and set(x["data"]) == set(ARMS)
        answers = {}
        if final:
            y = read(f"labels/{r}/records.json")
            assert y["r"] == r and y["steps"] == 96
            for i, a in enumerate(ACTIONS):
                answers[a] = np.array(
                    [
                        check(v, a, s, base(r) + 100000 + 100 * i + j)
                        for j, (v, s) in enumerate(zip(y["data"][a], e[a], strict=True))
                    ]
                )
                positive += int(answers[a].sum())
        rows = {
            arm: audit_arm(r, arm, v, p, e, answers) for arm, v in x["data"].items()
        }
        assert x["steps"] == sum(w[-1]["steps"] for w in rows.values())
        total += x["steps"]
        result.append(rows)
    dump(
        root / (mode + ".json"),
        dict(
            roots=result,
            steps=total,
            positive=positive,
            summary=summarize(result) if final else {},
        ),
    )
    print(mode, "OK", len(result), total, positive)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
