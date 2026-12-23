"""Recompute v13 from saved raw rows. No simulator, graph, or matrix code imports."""

from pathlib import Path
from hashlib import sha256
from itertools import product
from statistics import mean, stdev
from math import log2, isclose
from collections import Counter
from random import Random
import json, sys
import numpy as np
from src.environments.mars_schema_v10 import INPUTS, goal, SCOPE

NAMES = [s.subject for s in INPUTS]
KEY = {s.subject: s.key for s in INPUTS}
Z = np.asarray(list(product([0, 1], repeat=9)), dtype=int)
W = 0.5 ** Z.sum(axis=1)
H = ("natural", "alpha", "beta")
A = (
    "random",
    "reuse",
    "count",
    "rule",
    "progress",
    "coverage",
    "brier",
    "script",
    "main",
    "no_info",
    "no_skill",
    "no_price",
    "pooled",
    "adaptive",
)


def eq(a, b):
    assert isclose(a, b, rel_tol=1e-10, abs_tol=1e-11), (a, b)


def mask(s):
    return (Z @ np.array([v in s for v in NAMES], int)) == 0


def check_row(a, v, s):
    e = v["row"]
    assert e["before_state"] == {k: t not in s for t, k in KEY.items()}
    assert (
        e["environment_scope"] == {"scope": SCOPE} and e["evidence_validity"] == "valid"
    )
    assert e["intervention_metadata"]["base_id"] == f'{v["seed"]}/{a}'
    assert len(v["log"]) == 1 and v["log"][0]["action"] == a
    y = v["log"][0]["inventory"][a[5:]] > 0
    assert e["after_state"] == {goal(a).key: y}
    return y


def check_run(run, practice, pre):
    assert (
        len(run.get("pre", [])) == pre
        and len(run["practice"]) == practice
        and len(run["checks"]) == 12
    )
    seeds = [v["seed"] for k in ("pre", "practice", "checks") for v in run.get(k, [])]
    ok = all(row["hit"] for row in run["checks"])
    assert bool(run["module"]) == ok
    if ok:
        assert run["module"]["spi_id"] == run["spi"]
        assert run["module"]["experience_summary"] == dict(samples=12, successes=12)
    return seeds


def choices(arm, bid, menu, old, seed, forecasts):
    ranks = {}
    for t, opt in menu.items():
        if arm == "reuse" and t != old:
            continue
        z = bid["bids"][t]
        n = len(opt)
        fixed = 0 if t == old else 12 if arm == "script" else 16
        f = forecasts[arm if arm in ("adaptive", "pooled") else "independent"]
        q, d = (1, 0) if fixed != 16 else (f[z["key"]]["q"], f[z["key"]]["delta"])
        eq(z["q"], q)
        eq(z["d"], d)
        c = fixed + q * 3 * n
        eq(z["cost"], c)
        assert z["cap"] == fixed + 3 * n <= 36
        bits = sum(v["bits"] for v in opt.values())
        if arm == "rule":
            bits = sum(v["rule"] for v in opt.values())
        if arm == "count":
            bits = n * (log2(3) - 2 / 3)
        val = (
            q * bits * (arm != "no_info")
            + 0.4 * d * (arm != "no_skill")
            - 0.045 * c * (arm != "no_price")
        )
        val = {
            "random": 1,
            "coverage": q * n,
            "progress": abs(d),
            "brier": q * sum(v["gain"] for v in opt.values()),
        }.get(arm, val)
        eq(z["value"], val)
        if val > 1e-12:
            ranks[t] = (val, c, z["key"])
    best = max((v[0] for v in ranks.values()), default=0)
    same = sorted(t for t, v in ranks.items() if best - v[0] <= 1e-12)
    assert bid["tie"] == (len(same) > 1 and arm != "random")
    pick = (
        Random(seed).choice(same)
        if same and arm == "random"
        else min(same, key=lambda t: ranks[t][1:], default=None)
    )
    assert bid["target"] == pick
    return pick


def inspect_root(r, p, exam, x, y, labels):
    start = 1200000000 + 120000 * r
    assert (
        x["p"] == p
        and p["old"] == ("table", "furnace")[r % 2]
        and p["k"] == 1 + r // 2 % 3
    )
    seeds = check_run(x["prior"], 9, 0)
    assert x["prior"]["module"] and len(x["history"]) == 9
    for key, runs in x["history"].items():
        assert len(runs) == 4
        for run in runs:
            assert run["spi"] == key
            seeds += check_run(run, 4, 12)
        f = x["forecasts"]["independent"][key]
        eq(f["q"], (1 + sum(bool(z["module"]) for z in runs)) / 6)
        eq(
            f["delta"],
            sum(
                sum(v["hit"] for v in z["checks"]) - sum(v["hit"] for v in z["pre"])
                for z in runs
            )
            / 48,
        )
    assert len(seeds) == 1029
    future = []
    assert len(y["paths"]) == 5
    for name, path in y["paths"].items():
        m, t = name.split("/")
        run = path["run"] or x["prior"]
        assert run["spi"] == path["spi"]["spi_id"]
        if m != "reuse":
            future += check_run(run, *((4, 12) if m == "develop" else (0, 0)))
        assert set(path["probes"]) == (set(exam) if run["module"] else set())
        for a, z in path["probes"].items():
            assert z["target"] == t and z["action"] == a and z["seed"] // 4 % 3 < p["k"]
            future.append(z["seed"])
            assert check_row(
                a, dict(seed=z["seed"], row=z["control"], log=z["control_steps"]), []
            )
            assert len(z["trial_steps"]) == 1 + int(z["trial"] is not None)
            if z["trial"] is not None:
                assert z["trial"]["intervention_metadata"]["removed"] == KEY[t]
                check_row(
                    a,
                    dict(seed=z["seed"], row=z["trial"], log=z["trial_steps"][1:]),
                    [t],
                )
    answer = {}
    if labels:
        for a, states in exam.items():
            assert len(labels[a]) == 16
            answer[a] = [check_row(a, v, s) for v, s in zip(labels[a], states)]
            seeds.extend(v["seed"] for v in labels[a])
    assert len(exam) == 6
    for a, states in exam.items():
        used = {frozenset(s) for h in H for s in p["history"][h][a]}
        both = {frozenset(s) for s in states + p["ref"][a]}
        assert (
            len(states) == 16
            and len(both) == 32
            and not used & both
            and min(map(len, both)) >= 2
        )
    result = {}
    for h in H:
        w = x["windows"][h]
        menu = w["options"]
        post = y["windows"][h]
        before = post["before"]
        assert set(w["choices"]) == set(post["results"]) == set(A)
        strict, models, targets = {}, {}, set()
        counts = Counter()
        for a, states in exam.items():
            rows = x["rows"][h][a]
            assert len(rows) == len(p["history"][h][a])
            prior = W.copy()
            failures = set()
            for row, s in zip(rows, p["history"][h][a]):
                seeds.append(row["seed"])
                hit = check_row(a, row, s)
                if not hit:
                    failures.add(frozenset(s))
                prior *= mask(s) == hit
            assert prior.sum() > 0
            prior /= prior.sum()
            mat = np.array([mask(s) for s in states], float)
            b = mat @ prior
            assert np.allclose(b, before[a], atol=1e-10, rtol=0)
            models[a] = (prior, mat)
            known = {v for j, v in enumerate(NAMES) if Z[prior > 0, j].min() == 1}
            relevant = {v for j, v in enumerate(NAMES) if Z[prior > 0, j].max() == 1}
            public = p["history"][h][a] + p["ref"][a] + [[v] for v in NAMES]
            projected = {frozenset(s) & relevant for s in public}
            strict[a] = [frozenset(s) & relevant not in projected for s in states]
            counts["projected"] += 16 - sum(strict[a])
            counts["certain"] += int(((b < 1e-11) | (b > 1 - 1e-11)).sum())
            counts["multi"] += sum(
                len(set(s) & (relevant - known)) >= 2 for s in states
            )
            if h != "natural" and "wood" not in a:
                continue
            for t in ("table", "tree", "furnace"):
                if t not in relevant - known:
                    continue
                targets.add((t, a))
                v = menu[t][a]
                valid = mask([t])
                prob = prior @ valid
                eq(v["bits"], -prob * log2(prob) - (1 - prob) * log2(1 - prob))
                assert v["m"] == sum(t in s and not s & known for s in failures)
                ref = np.array([mask(s) for s in p["ref"][a]], float)
                mean_pred = ref @ prior
                drop = mean_pred * (1 - mean_pred)
                for cond in (valid, ~valid):
                    pw = prior * cond
                    pp = ref @ pw / pw.sum()
                    drop -= pw.sum() * pp * (1 - pp)
                eq(v["gain"], drop.mean() / 6)
        assert targets == {(t, a) for t, o in menu.items() for a in o}
        vals = [v for o in menu.values() for v in o.values()]
        for v in vals:
            eq(
                v["rule"],
                (log2(3) - 2 / 3) / (1 + v["m"]) / mean(1 / (1 + j["m"]) for j in vals),
            )
        if labels:
            for a, (prior, mat) in models.items():
                assert np.any(
                    (prior > 0) & np.all(mat == np.array(answer[a])[:, None], axis=0)
                )

        def score(pred):
            if not labels:
                return {}
            losses = {a: (np.array(pred[a]) - answer[a]) ** 2 for a in exam}
            return dict(
                loss=float(np.mean(list(losses.values()))),
                wood=float(np.mean([v for a, v in losses.items() if "wood" in a])),
                strict=float(
                    np.mean(
                        [
                            l
                            for a, z in losses.items()
                            for l, keep in zip(z, strict[a])
                            if keep
                        ]
                    )
                ),
            )

        results = {}
        for arm in A:
            bid = w["choices"][arm]
            z = post["results"][arm]
            t = choices(arm, bid, menu, p["old"], start + 900, x["forecasts"])
            mode = (
                "pause"
                if t is None
                else (
                    "reuse"
                    if t == p["old"]
                    else "script" if arm == "script" else "develop"
                )
            )
            assert (t, mode) == (z["target"], z["mode"])
            cost = valid = 0
            failed = False
            probes = {}
            if t:
                path = y["paths"][mode + "/" + t]
                if mode != "script":
                    assert bid["bids"][t]["key"] == path["spi"]["spi_id"]
                run = path["run"]
                if run:
                    cost = len(run["checks"]) + len(run["practice"])
                    failed = not run["module"]
                if not failed:
                    probes = {a: path["probes"][a] for a in menu[t]}
            for a, (prior, mat) in models.items():
                wts = prior.copy()
                if a in probes:
                    q = probes[a]
                    cost += len(q["control_steps"]) + len(q["trial_steps"])
                    if q["trial"]:
                        valid += 1
                        wts *= mask([t]) == q["trial"]["after_state"][goal(a).key]
                        wts /= wts.sum()
                assert np.allclose(mat @ wts, z["after"][a], atol=1e-10, rtol=0)
                if labels:
                    assert np.any(
                        (wts > 0) & np.all(mat == np.array(answer[a])[:, None], axis=0)
                    )
            assert (cost, valid, failed) == (
                z["steps"],
                z["valid"],
                z["failed"],
            ) and cost <= 36
            results[arm] = dict(
                mode=mode,
                target=t,
                tie=bid["tie"],
                ns=bid["ns"],
                steps=cost,
                valid=valid,
                failed=failed,
                **score(z["after"]),
            )
        result[h] = dict(pre=score(before), results=results, counts=dict(counts))
    all_seeds = seeds + future
    assert len(all_seeds) == len(set(all_seeds)) and all(
        start <= s < start + 120000 for s in all_seeds
    )
    return dict(
        windows=result,
        positive=sum(sum(v) for v in answer.values()),
        future=len(future)
        + sum(
            len(z["trial_steps"])
            for path in y["paths"].values()
            for z in path["probes"].values()
        ),
    )


def summary(roots):
    out = {}
    for name, hs in (
        ("natural", H[:1]),
        ("mirror", H[1:]),
        ("alpha", H[1:2]),
        ("beta", H[2:]),
    ):
        rows = [[r["windows"][h] for h in hs] for r in roots]
        ws = [v for root in rows for v in root]
        group = dict(
            pre={k: mean(w["pre"][k] for w in ws) for k in ("loss", "wood", "strict")},
            counts={
                k: sum(w["counts"][k] for w in ws)
                for k in ("certain", "multi", "projected")
            },
            arms={},
        )
        for arm in A:
            ranks = [w["results"][arm] for w in ws]
            diffs = [
                mean(
                    w["results"][arm]["loss"] - w["results"]["main"]["loss"]
                    for w in root
                )
                for root in rows
            ]
            changed = [
                w
                for w in ws
                if w["results"][arm]["target"] != w["results"]["main"]["target"]
            ]
            strict = sum(
                not w["results"][arm]["tie"] and not w["results"]["main"]["tie"]
                for w in changed
            )
            group["arms"][arm] = dict(
                **{k: mean(v[k] for v in ranks) for k in ("loss", "wood", "strict")},
                **{
                    k: sum(v[k] for v in ranks)
                    for k in ("steps", "valid", "failed", "tie", "ns")
                },
                modes=dict(Counter(v["mode"] for v in ranks)),
                diff=mean(diffs),
                sd=stdev(diffs),
                wins=sum(v > 1e-12 for v in diffs),
                losses=sum(v < -1e-12 for v in diffs),
                changed=len(changed),
                strict_changes=None if arm == "random" else strict,
                flips=sum(
                    r["windows"]["alpha"]["results"][arm]["target"]
                    != r["windows"]["beta"]["results"][arm]["target"]
                    for r in roots
                ),
            )
        out[name] = group
    return out


def main(g, l, phase):
    if not __debug__ or phase not in ("precheck", "audit"):
        raise ValueError("enable assertions and specify phase")
    final = phase == "audit"

    def read(rel):
        return json.loads((g / rel).read_bytes())

    def digest(rel):
        return sha256((g / rel).read_bytes()).hexdigest()

    names = ["split", "choose", "predict"] + (["labels"] if final else [])
    for name in ["before", "analysis", *names] + (["precheck"] if final else []):
        for line in (l / (name + ".sha256")).read_text().splitlines():
            h, path = line.split(maxsplit=1)
            assert sha256(Path(path).read_bytes()).hexdigest() == h
    assert len({digest(n + "/world_terr_npc_ach/world.yaml") for n in names[1:]}) == 1
    public, exam = read("split/public.json"), read("split/exam.json")
    x, y = read("choose/records.json"), read("predict/records.json")
    assert x["bound"] == [digest("split/public.json")]
    assert y["bound"] == [digest("split/exam.json"), digest("choose/records.json")]
    if final:
        z = read("labels/records.json")
        assert z["bound"] == y["bound"] + [digest("predict/records.json")]
        assert read("labels/runtime.json")["steps"] == 1152
    roots = [
        inspect_root(i, *vals)
        for i, vals in enumerate(
            zip(
                public,
                exam,
                x["roots"],
                y["roots"],
                z["roots"] if final else [None] * 12,
                strict=True,
            )
        )
    ]
    assert len(roots) == 12 and read("choose/runtime.json")["steps"] == 13236
    assert read("predict/runtime.json")["steps"] == sum(r["future"] for r in roots)
    with (g / (phase + ".json")).open("x") as fp:
        json.dump(
            dict(roots=roots, summary=summary(roots) if final else {}),
            fp,
            allow_nan=False,
        )
    print(phase, "OK", len(roots) * len(A) * len(H), "windows")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
