"""Replay the retained v15b sources and score independent one-step tests."""

from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, stdev
from hashlib import sha256
from math import log2
import sys, json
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
from experiments.mars_capacity_v15b import (
    ROOTS,
    ARMS,
    TASKS,
    TARGETS,
    ACTIONS,
    SCOPE,
    base,
    digest,
    dump,
    schedule,
)


def verify_log(log, name):
    for line in (log / (name + ".sha256")).read_text().splitlines():
        h, p = line.split(maxsplit=1)
        assert sha256(Path(p).read_bytes()).hexdigest() == h


def compare(z, mods, hist, arm, seed, post, ref):
    options = z["options"]
    assert set(TARGETS) - mods <= set(options) <= set(TARGETS)
    computed = {}
    for t, v in options.items():
        old = t in mods
        assert v["reuse"] == old and v["hist"] == hist[t]
        assert v["script"] == (arm == "script" and t in TARGETS[:3])
        n = len(v["questions"])
        assert n or not old
        fixed = 0 if old else 12 if v["script"] else 16
        table = ANS[index([t])]
        info = 0.0
        gain = 0.0
        for a, w in post.items():
            yes = w * table
            no = w * (~table)
            if yes.sum() == 0 or no.sum() == 0:
                assert a not in v["questions"]
                continue
            p = yes.sum() / w.sum()
            h = -p * log2(p) - (1 - p) * log2(1 - p)
            assert abs(h - v["questions"][a]["bits"]) < 1e-10
            info += h
            if arm == "brier":
                u = ANS[[index(s) for s in ref[a]]]
                spread = u @ (yes / yes.sum() - no / no.sum())
                one = p * (1 - p) * float(np.mean(spread**2)) / len(post)
                assert abs(one - v["questions"][a]["gain"]) < 1e-10
                gain += one
        if fixed + 3 * n > z["left"]:
            continue
        q = 1.0 if fixed != 16 else 1 / (len(hist[t]) + 2)
        assert old or 12 not in hist[t]
        delta = sum(t in g and mods.isdisjoint(g) for g in TASKS) * q / 12
        prev = 0 if old or len(hist[t]) < 2 else (hist[t][-1] - hist[t][-2]) / 12
        value = {
            "library": delta,
            "script": delta,
            "previous": prev,
            "flat": 0 if old else q / 6,
        }.get(arm, 0.0)
        c = fixed + 3 * q * n
        score = q * info + 0.4 * value - 0.045 * c
        if arm == "all":
            score = 1 if old else 2 + 1 / (1 + len(hist[t]))
        if arm == "brier":
            score = q * gain
        b = z["bids"][t]
        for k, u in dict(
            cap=fixed + 3 * n,
            cost=c,
            q=q,
            extra=delta,
            bonus=value,
            legacy=prev,
            value=score,
        ).items():
            assert abs(b[k] - u) < 1e-10, (k, u, b)
        computed[t] = score
    assert set(computed) == set(z["bids"])

    def pick(scores):
        top = max([0.0, *scores.values()])
        candidates = [t for t, v in scores.items() if v > 1e-12 and top - v <= 1e-12]
        return min(
            candidates,
            key=lambda t: (z["bids"][t]["cost"], digest([seed, t])),
            default=None,
        ), len(candidates)

    chosen, k = pick(computed)
    assert z["target"] == chosen
    out = Counter()
    if arm == "library":
        out["quotes"] += len(computed)
        out["decisions"] += 1
        out["nonzero"] += sum(x["bonus"] > 0 for x in z["bids"].values())
        for name in ("zero", "flat"):
            alt = {
                t: v
                - 0.4 * z["bids"][t]["bonus"]
                + (
                    0.4 * z["bids"][t]["q"] / 6
                    if name == "flat" and t not in mods
                    else 0
                )
                for t, v in computed.items()
            }
            other, m = pick(alt)
            out[name] += other != chosen
            out[name + "_strict"] += other != chosen and k <= 1 and m <= 1
    return out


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


def aggregate(roots):
    out = {}
    for arm in ARMS:
        fields = {}
        for k in (
            "capacity",
            "loss",
            "single",
            "either",
            "modules",
            "steps",
            "estimated",
        ):
            values = [[row[k] for row in root[arm]["waves"]] for root in roots]
            fields[k] = [mean(col) for col in zip(*values)]
            if k in ("loss", "capacity"):
                diff = [
                    (1 if k == "capacity" else -1)
                    * (mean(row[k] for row in root["library"]["waves"]) - mean(v))
                    for root, v in zip(roots, values, strict=True)
                ]
                fields[k + "_diff"] = dict(
                    mean=mean(diff),
                    sd=stdev(diff),
                    wins=sum(x > 1e-12 for x in diff),
                    losses=sum(x < -1e-12 for x in diff),
                )
        fields["counts"] = dict(
            sum((Counter(x[arm]["counts"]) for x in roots), Counter())
        )
        out[arm] = fields
    return out


def run(root, log, phase):
    assert __debug__ and phase in ("precheck", "audit")
    final = phase == "audit"
    for name in ["before", "split", "learn", "analysis"] + (
        ["precheck", "evaluate"] if final else []
    ):
        verify_log(log, name)

    def read(rel):
        return json.loads((root / rel).read_bytes())

    public, exam = read("public.json"), read("exam.json")
    roots = []
    steps = test = 0
    for r in ROOTS:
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
        assert x["r"] == r and set(x["data"]) == set(ARMS)
        answers = {}
        if final:
            y = read(f"evaluate/{r}/records.json")
            assert y["r"] == r and set(y["data"]["panel"]) == set(ARMS)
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
        roots=roots,
        steps=steps,
        evaluation_steps=test,
        summary=aggregate(roots) if final else {},
    )
    print(phase, "OK", len(roots), steps, test)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    root, log, phase = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    dump(root / (phase + ".json"), run(root, log, phase))
