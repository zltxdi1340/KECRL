"""Independent forecast arithmetic and replay of frozen v16 real-action records."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev
from math import log2
from itertools import product
import json, sys
import numpy as np
from experiments.mars_growth_audit_v14 import (
    ANS,
    PRIOR,
    check,
    index,
    replay,
    Position,
    Placement,
)
from experiments.mars_capacity_audit_v15b import verify_log
from experiments.mars_capacity_v15b import (
    TASKS,
    TARGETS,
    ACTIONS,
    base,
    digest,
    dump,
    schedule,
)
from experiments.mars_learnability_v16 import LIVE_ROOTS, PANEL_ROOTS, order, METHODS


def moving(t):
    return t in ("tree", "table", "furnace")


def conditional(t, h, k=1):
    # Instead of permuting actions, reconstruct the distribution of first
    # passing blocks for the three contexts, weighted by their gate visits.
    if not moving(t):
        assert not h
        return 1.0
    cases = product((1, 1, 1, 2), (1, 1, 2, 3), (1, 1, 2, 3))

    def hits(rounds, n):
        return sum(w for w, b in zip((6, 3, 3), rounds) if b <= n)

    possible = [z for z in cases if all(hits(z, i) == v for i, v in enumerate(h, 1))]
    assert possible
    return mean(int(max(z) <= len(h) + k) for z in possible)


def reconstruct(t, hist):
    own = hist.get(t, [])
    assert 12 not in own
    j = len(own)
    pool = {u: int(s[j] == 12) for u, s in hist.items() if u != t and len(s) > j}
    family = {u: y for u, y in pool.items() if moving(t) == moving(u)}
    linked = [y for u, y in family.items() if hist[u][:j] == own]
    q = conditional(t, own)
    return dict(
        legacy=1 / (2 + j),
        pooled=(1 + sum(pool.values())) / (2 + len(pool)),
        family=(1 + sum(family.values())) / (2 + len(family)),
        static=conditional(t, []),
        rank=q,
        blend=(q * 2 + sum(linked)) / (len(linked) + 2),
    )


def context_check(t, run):
    v = Counter(z["context"] for z in run["practice"])
    m = Counter(z["context"] for z in run["checks"])
    assert set(v) == set(m)
    assert sorted((v[k], m[k]) for k in v) == (
        [(1, 3), (1, 3), (2, 6)] if moving(t) else [(4, 12)]
    )


def events(folder):
    return [json.loads(s) for s in (folder / "events.jsonl").read_text().splitlines()]


def audit_panel(folder, r):
    x = json.loads((folder / "records.json").read_bytes())
    assert x["r"] == r and x["data"]["order"] == order(r)
    hist = defaultdict(list)
    policies = {}
    seq = iter(events(folder))
    out = []
    for j, batch in enumerate(order(r)):
        for t in batch:
            if 12 in hist[t]:
                continue
            assert len(hist[t]) == j
            pre = next(seq)
            assert pre == dict(
                kind="prediction",
                target=t,
                depth=j,
                q=reconstruct(t, hist),
                curve=[conditional(t, hist[t], b) for b in (1, 2, 3)],
            )
            obs = next(seq)
            assert obs["target"] == t and obs["kind"] == "outcome" and obs["depth"] == j
            run = obs["run"]
            offset = base(r) + 9000 * (1 + TARGETS.index(t))
            if not j:
                policies[t] = (Position if moving(t) else Placement)(offset)
            p = policies[t]
            context_check(t, run)
            start = offset + 90 * j
            assert len(run["checks"]) == 12 and len(run["practice"]) == 4
            for i, row in enumerate(run["practice"]):
                assert row["seed"] == start + 3 * i + i % 3
                p.update(row["context"], replay(row, t, p))
            passed = 0
            for i, row in enumerate(run["checks"]):
                assert row["seed"] == start + 18 + i
                passed += replay(row, t, p)
            assert (
                p.order == run["order"]
                and passed == run["hits"]
                and bool(run["module"]) == (passed == 12)
            )
            if passed == 12:
                assert run["module"]["policy_ref"] == digest(p.order)
            out.append(
                dict(target=t, depth=j, q=pre["q"], hit=int(passed == 12), hits=passed)
            )
            hist[t].append(passed)
    assert next(seq, None) is None and len(hist) == 6 and x["steps"] == 16 * len(out)
    return out


def paired(d):
    return dict(
        mean=mean(d),
        sd=stdev(d) if len(d) > 1 else None,
        wins=sum(v > 1e-12 for v in d),
        ties=sum(abs(v) <= 1e-12 for v in d),
        losses=sum(v < -1e-12 for v in d),
    )


def prediction_metrics(roots):
    res = {}
    for name, predicate in (
        ("first", lambda x: not x["depth"]),
        ("total", lambda x: True),
        ("retry", lambda x: x["depth"] > 0),
        ("move", lambda x: not x["depth"] and moving(x["target"])),
        ("place", lambda x: not x["depth"] and not moving(x["target"])),
        ("second", lambda x: x["depth"] == 1),
        ("third", lambda x: x["depth"] == 2),
    ):
        groups = [[x for x in root if predicate(x)] for root in roots]
        groups = [z for z in groups if z]
        rows = [z for group in groups for z in group]
        if not rows:
            continue
        err = {
            m: [mean((x["q"][m] - x["hit"]) ** 2 for x in group) for group in groups]
            for m in METHODS
        }
        data = {}
        for m in METHODS:
            buckets = defaultdict(list)
            for z in rows:
                buckets[min(int(5 * z["q"][m]), 4)].append(z)
            bins = {
                k: dict(
                    n=len(v),
                    prob=mean(x["q"][m] for x in v),
                    actual=mean(x["hit"] for x in v),
                )
                for k, v in buckets.items()
            }
            data[m] = dict(
                brier=mean(err[m]),
                prob=mean(z["q"][m] for z in rows),
                paired=paired(
                    [v - y for v, y in zip(err[m], err["rank"], strict=True)]
                ),
                calibration=bins,
                ece=sum(b["n"] * abs(b["prob"] - b["actual"]) for b in bins.values())
                / len(rows),
            )
        res[name] = dict(
            n=len(rows),
            roots=len(groups),
            passed=sum(x["hit"] for x in rows),
            methods=data,
        )
    return res


def compare(z, mods, hist, arm, seed, post, ref):
    options = z["options"]
    assert set(TARGETS) - mods <= set(options) <= set(TARGETS)
    computed = {}
    counts = Counter()
    for t, v in options.items():
        old = t in mods
        assert v["reuse"] == old and not v["script"] and v["hist"] == hist[t]
        n = len(v["questions"])
        assert n or not old
        fixed = 0 if old else 16
        table = ANS[index([t])]
        info = 0.0
        for a, w in post.items():
            yes = w * table
            no = w * (~table)
            if yes.sum() == 0 or no.sum() == 0:
                assert a not in v["questions"]
                continue
            p = yes.sum() / w.sum()
            h = -p * log2(p) - (1 - p) * log2(1 - p)
            assert abs(v["questions"][a]["bits"] - h) < 1e-10
            info += h
        if fixed + 3 * n > z["left"]:
            continue
        all_q = None if old else reconstruct(t, hist)
        q = 1.0 if old else all_q[arm]
        marginal = sum(t in g and mods.isdisjoint(g) for g in TASKS) * q / 12
        cost = fixed + 3 * q * n
        value = q * info + 0.4 * marginal - 0.045 * cost
        bid = z["bids"][t]
        assert bid["alternatives"] == all_q
        for k, u in dict(
            q=q, extra=marginal, cap=fixed + 3 * n, cost=cost, value=value
        ).items():
            assert abs(bid[k] - u) < 1e-10
        computed[t] = value
    assert set(computed) == set(z["bids"])
    best = max([0.0] + list(computed.values()))
    chosen = min(
        (t for t, u in computed.items() if u > 1e-12 and best - u <= 1e-12),
        key=lambda t: (z["bids"][t]["cost"], digest([seed, t])),
        default=None,
    )
    assert chosen == z["target"]
    if chosen is None:
        counts["voluntary" if computed else "budget" if options else "empty"] += 1
    elif chosen not in mods:
        counts["move" if moving(chosen) else "place"] += 1
        counts["failed"] += int(not z["run"]["module"])
        counts["retries"] += bool(hist[chosen])
        context_check(chosen, z["run"])
    else:
        counts["reuse"] += 1
    return counts


def audit_stream(r, arm, waves, p, e, answers, panel):
    counts = Counter()
    modules = set()
    used = set()

    def add(s):
        assert base(r) <= s < base(r) + 100000 and s not in used
        used.add(s)

    policies = {}
    hist = defaultdict(list)
    post = {}
    results = []
    turn = 0
    assert len(waves) == 3
    for w, row in enumerate(waves):
        assert set(row["incoming"]) == set(p["order"][w * 2 : w * 2 + 2])
        for a, observations in row["incoming"].items():
            post[a] = PRIOR.copy()
            for j, (v, s) in enumerate(
                zip(observations, p["exposure"][a], strict=True)
            ):
                seed = base(r) + 100 * ACTIONS.index(a) + j
                add(seed)
                y = check(v, a, s, seed)
                assert j or y
                post[a] *= ANS[index(s)] == y
        paid = 6
        for z in row["decisions"]:
            assert z["turn"] == turn and z["left"] == 78 - paid
            turn += 1
            counts.update(compare(z, modules, hist, arm, base(r), post, p["ref"]))
            t = z["target"]
            if t is None:
                assert z is row["decisions"][-1] and z["paid"] == 0 and not z["probes"]
                break
            cost = 0
            offset = base(r) + 9000 * (1 + TARGETS.index(t))
            if t not in modules:
                run = z["run"]
                script = arm == "script" and t in TARGETS[:3]
                if not hist[t]:
                    policies[t] = (
                        None
                        if script
                        else (Position if t in TARGETS[:3] else Placement)(offset)
                    )
                pol = policies[t]
                start = offset + 90 * len(hist[t])
                assert (
                    len(run["practice"]) == (0 if script else 4)
                    and len(run["checks"]) == 12
                )
                for j, v in enumerate(run["practice"]):
                    assert v["seed"] == start + j * 3 + j % 3
                    add(v["seed"])
                    pol.update(v["context"], replay(v, t, pol))
                hits = 0
                for j, v in enumerate(run["checks"]):
                    assert v["seed"] == start + 18 + j
                    add(v["seed"])
                    hits += replay(v, t, pol)
                assert run["hits"] == hits and bool(run["module"]) == (hits == 12)
                assert run["order"] == (pol.order if pol else None)
                hist[t].append(hits)
                cost = len(run["practice"]) + 12
                counts["attempts"] += 1
                if hits == 12:
                    mod = run["module"]
                    assert mod["policy_ref"] == (
                        digest(pol.order) if pol else "visible_v10"
                    )
                    assert (
                        mod["spi_id"]
                        == row["specs"][t]["spi_id"]
                        == z["options"][t]["spi"]
                    )
                    modules.add(t)
            else:
                assert "run" not in z
            assert set(z["probes"]) == (
                set(z["options"][t]["questions"]) if t in modules else set()
            )
            for a, v in z["probes"].items():
                seed = offset + 4500 + 100 * ACTIONS.index(a)
                add(seed)
                assert check(v["control"], a, [], seed)
                assert v["move"]["seed"] == seed and v["move"]["step"] == v["steps"][0]
                ok = replay(v["move"], t, policies[t])
                assert ok == (v["trial"] is not None)
                if ok:
                    response = check(
                        dict(seed=seed, row=v["trial"], log=v["steps"][1:]),
                        a,
                        [t],
                        seed,
                    )
                    post[a] *= ANS[index([t])] == response
                cost += 1 + len(v["steps"])
            assert cost == z["paid"] <= z["bids"][t]["cap"]
            paid += cost
        assert paid == row["steps"] <= 78 and row["modules"] == sorted(modules)
        assert paid == 78 or row["decisions"][-1]["target"] is None
        assert set(post) == set(row["predictions"])
        scores = []
        for a, wt in post.items():
            assert wt.sum() > 0
            pred = np.array(row["predictions"][a])
            assert np.allclose(ANS @ (wt / wt.sum()), pred, rtol=0, atol=1e-10)
            if answers:
                ids = [index(s) for s in e[a]]
                assert np.any(
                    (wt > 0) & np.all(ANS[ids] == answers[a][:, None], axis=0)
                )
                scores.append(float(np.mean((pred[ids] - answers[a]) ** 2)))
        result = dict(
            steps=paid,
            modules=len(modules),
            estimated=sum(not modules.isdisjoint(g) for g in TASKS) / 12,
        )
        if panel:
            hits = []
            assert len(panel) == 3 and len(panel[w]) == 12
            for i, (g, trial) in enumerate(zip(TASKS, panel[w], strict=True)):
                t = next((k for k in g if k in modules), None)
                assert t == trial["target"] and len(trial["runs"]) == (9 if t else 0)
                good = 0
                for j, v in enumerate(trial["runs"]):
                    assert v["seed"] == base(r) + 200000 + 900 * w + 18 * i + j
                    good += replay(v, t, policies[t])
                    counts["test_steps"] += 1
                hits.append(good / 9)
            result.update(
                loss=mean(scores),
                capacity=mean(hits),
                single=mean(hits[:6]),
                either=mean(hits[6:]),
            )
        results.append(result)
    return dict(waves=results, counts=dict(counts))


def decision_metrics(roots):
    out = {}
    for arm in METHODS:
        fields = {}
        for k in ("capacity", "loss", "modules", "steps", "single", "either"):
            rows = [[v[k] for v in root[arm]["waves"]] for root in roots]
            fields[k] = [mean(col) for col in zip(*rows)]
            if k in ("loss", "capacity"):
                fields[k + "_diff"] = paired(
                    [
                        (1 if k == "capacity" else -1)
                        * (mean(v[k] for v in root["rank"]["waves"]) - mean(row))
                        for root, row in zip(roots, rows, strict=True)
                    ]
                )
        fields["counts"] = dict(
            sum((Counter(v[arm]["counts"]) for v in roots), Counter())
        )
        out[arm] = fields
    return out


def run(root, log, phase):
    assert __debug__ and phase in ("precheck", "audit")
    final = phase == "audit"
    for name in ["before", "analysis", "split", "learn", "panel"] + (
        ["precheck", "evaluate"] if final else []
    ):
        verify_log(log, name)

    def read(rel):
        return json.loads((root / rel).read_bytes())

    panels = [audit_panel(root / f"panel/{r}", r) for r in PANEL_ROOTS]
    metrics = prediction_metrics(panels)
    public, exam = read("public.json"), read("exam.json")
    roots = []
    steps = test = 0
    for r in LIVE_ROOTS:
        p, e = public[str(r)], exam[str(r)]
        assert (p, e) == schedule(r)
        for a, s in e.items():
            ids = {index(v) for v in s + p["ref"][a]}
            assert (
                len(ids) == 32
                and not ids & {index(v) for v in p["exposure"][a]}
                and all(len(v) >= 2 for v in s)
            )
        x = read(f"learn/{r}/records.json")
        assert x["r"] == r and set(x["data"]) == set(METHODS)
        entries = events(root / f"learn/{r}")
        assert entries == [
            dict(method=m, turn=z["turn"], target=z["target"], bids=z["bids"])
            for m in METHODS
            for w in x["data"][m]
            for z in w["decisions"]
        ]
        answers = {}
        if final:
            y = read(f"evaluate/{r}/records.json")
            assert y["r"] == r and set(y["data"]["panel"]) == set(METHODS)
            for i, a in enumerate(ACTIONS):
                answers[a] = np.array(
                    [
                        check(v, a, s, base(r) + 100000 + 100 * i + j)
                        for j, (v, s) in enumerate(
                            zip(y["data"]["labels"][a], e[a], strict=True)
                        )
                    ]
                )
        rows = {}
        for arm, waves in x["data"].items():
            rows[arm] = audit_stream(
                r, arm, waves, p, e, answers, y["data"]["panel"][arm] if final else None
            )
        assert (
            sum(z["steps"] for row in rows.values() for z in row["waves"]) == x["steps"]
        )
        if final:
            assert (
                sum(row["counts"].get("test_steps", 0) for row in rows.values()) + 96
                == y["steps"]
            )
            test += y["steps"]
        steps += x["steps"]
        roots.append(rows)
    data = dict(
        panel_steps=sum(map(len, panels)) * 16,
        panel=panels,
        prediction=metrics,
        roots=roots,
        steps=steps,
        evaluation_steps=test,
        summary=decision_metrics(roots) if final else {},
    )
    print(phase, "OK", len(panels), len(roots), data["panel_steps"], steps, test)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    root, log, phase = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    dump(root / (phase + ".json"), run(root, log, phase))
