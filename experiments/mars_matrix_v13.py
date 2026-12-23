"""One-window CPU development comparison. Stages run as separate processes."""

from dataclasses import asdict
from itertools import combinations
from math import fsum, log2
from pathlib import Path
from random import Random
import sys, time
import numpy as np
import torch

from experiments.mars_decision_v11 import (
    BANK,
    BUDGET,
    PRICE,
    WEIGHT,
    GATE,
    STATE,
    TEMPLATE,
    WORLD,
    catalog,
    create,
    constants,
    digest,
    dump,
    engine,
    install,
    pair,
    record,
    step,
    train as prepare_old,
)
from experiments.mars_sharing_v12 import bind, train, schedule, CANDIDATES, load_checked
from src.algorithms.spi_sharing import estimate
from src.environments.mars_fixtures_v13 import FixtureLab
from src.environments.mars_schema_v10 import goal, MATERIALS, SCOPE, INPUTS
from src.knowledge.contracts import KnowledgeEvidence
from src.knowledge.intervention_goals import Questions
from src.planning.intervention import plan
from src.skills.intervention_spi import family
from src.skills.mars_position_v11 import Position
from src.skills.models import InMemoryQualifiedSkillLibrary

ACTIONS = tuple(
    "make_" + v + "_" + p
    for p in ("pickaxe", "sword")
    for v in ("wood", "stone", "iron")
)
KEY = {c.subject: c.key for c in INPUTS}
WOODS = (ACTIONS[0], ACTIONS[3])
HIST = ("natural", "alpha", "beta")
ARMS = (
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
UNIT = log2(3) - 2 / 3
ROOTS = range(12)
EPS = 1e-12
SCRIPT = "scripted_one_step_position_v10"
RULE = family(
    "position", SCOPE, "nearby", [False], MATERIALS, direct=True, program=SCRIPT, cap=1
)


def base(r):
    return 1200000000 + 120000 * r


def identities(r):
    seed = base(r)
    old = MATERIALS[r % 2]
    other = MATERIALS[1 - r % 2]
    rng = Random(seed)
    history = {h: {} for h in HIST}
    ref, exam = {}, {}
    for a in ACTIONS:
        history["natural"][a] = [[]] + [
            [t for t in KEY if rng.random() >= 0.70] for _ in range(4)
        ]
        for h, x, y in (("alpha", old, other), ("beta", other, old)):
            history[h][a] = (
                (
                    [[], ["wood"], ["tree"]]
                    + [
                        [v, z, w]
                        for v, z in ((x, "tree"), (y, "wood"))
                        for w in ("iron", "coal", "diamond")
                    ]
                )
                if a in WOODS
                else [[]]
            )
        used = {frozenset(s) for group in history.values() for s in group[a]}
        ref[a], exam[a] = [], []
        for n, m in ((2, 6), (3, 5), (4, 5)):
            pool = [list(s) for s in combinations(KEY, n) if frozenset(s) not in used]
            draw = rng.sample(pool, 2 * m)
            ref[a] += draw[:m]
            exam[a] += draw[m:]
    return dict(old=old, k=1 + (r // 2) % 3, history=history, ref=ref), exam


def graphs(rows):
    out = {}
    for a in ACTIONS:
        first, *rest = rows[a]
        q = Questions(
            BANK, KnowledgeEvidence(**first["row"]), target=goal(a), scope=SCOPE
        )
        for item in rest:
            q.ingest(KnowledgeEvidence(**item["row"]))
        out[a] = q
    return out


def state(s):
    return {key: t not in s for t, key in KEY.items()}


def reduction(g, key, ref):
    # Binary observation Z: Var(E[Y|Z]) = Cov(Y,Z)^2 / Var(Z).
    z = g.probability({**g.anchor, key: False})
    if not 0 < z < 1:
        raise ValueError("resolved question")
    terms = []
    for s in ref:
        u = state(s)
        joint = g.probability({**u, key: False})
        terms.append((joint - z * g.probability(u)) ** 2 / (z * (1 - z)))
    return fsum(terms) / len(ref)


def menu(gs, ref, lib, specs, actions):
    options = {}
    for a in actions:
        q = gs[a]
        edges = q.graph.edges()
        necessary = {p for p, w in edges.items() if w >= 1 - EPS}
        misses = {
            q.graph.base - x
            for x, y in q.graph.history
            if not y and not (necessary - x)
        }
        for d in q.demands():
            path = plan(d, STATE, BANK, [lib] if lib else [], [TEMPLATE])
            if path.status == "deferred":
                assert d.change.name == "inventory_at_least"
                continue
            (s,) = path.steps
            t = d.change.subject
            assert (
                lib.modules[s.module_id].spi_id if s.module_id else s.candidate.spi_id
            ) == specs[t].spi_id
            key = d.change.key
            m = sum(key in x for x in misses)
            options.setdefault(t, {})[a] = dict(bits=d.bits, m=m, weight=1 / (1 + m))
    vals = [v for o in options.values() for v in o.values()]
    for v in vals:
        v["rule"] = UNIT * len(vals) * v["weight"] / fsum(w["weight"] for w in vals)
    tic = time.perf_counter_ns()
    for t, o in options.items():
        for a, v in o.items():
            v["gain"] = reduction(gs[a].graph, KEY[t], ref[a]) / len(ACTIONS)
    return options, time.perf_counter_ns() - tic


def select(arm, options, old, ids, forecasts, seed):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    bids = {}
    method = arm if arm in ("pooled", "adaptive") else "independent"
    for t, o in sorted(options.items()):
        n = len(o)
        reused = t == old
        script = arm == "script" and not reused
        if arm == "reuse" and not reused:
            continue
        key = ids[t]
        q, d = (
            (1.0, 0.0)
            if reused or script
            else (forecasts[method][key]["q"], forecasts[method][key]["delta"])
        )
        fixed = 0 if reused else 12 if script else 16
        if not n or fixed + 3 * n > BUDGET:
            continue
        cost = fixed + 3 * q * n
        info = fsum(v["bits"] for v in o.values())
        if arm == "count":
            info = n * UNIT
        if arm == "rule":
            info = fsum(v["rule"] for v in o.values())
        value = (
            (0 if arm == "no_info" else q * info)
            + (0 if arm == "no_skill" else WEIGHT * d)
            - (0 if arm == "no_price" else PRICE * cost)
        )
        if arm == "progress":
            value = abs(d)
        elif arm == "coverage":
            value = q * n
        elif arm == "brier":
            value = q * fsum(v["gain"] for v in o.values())
        elif arm == "random":
            value = 1.0
        bids[t] = dict(value=value, q=q, d=d, cost=cost, cap=fixed + 3 * n, key=key)
    top = max([0.0] + [b["value"] for b in bids.values()])
    tied = [t for t, b in bids.items() if b["value"] >= top - EPS and b["value"] > EPS]
    selected = (
        Random(seed).choice(tied)
        if arm == "random" and tied
        else min(tied, key=lambda t: (bids[t]["cost"], bids[t]["key"]), default=None)
    )
    return dict(target=selected, tie=len(tied) > 1 and arm != "random", bids=bids)


def choose(lab, r, p):
    start = base(r)
    old, k = p["old"], p["k"]
    rows = {
        h: {
            a: [
                lab.response(start + 100 * i + 10 * j + l, a, s)
                for l, s in enumerate(p["history"][h][a])
            ]
            for j, a in enumerate(ACTIONS)
        }
        for i, h in enumerate(HIST)
    }
    anchor = KnowledgeEvidence(**rows["natural"][ACTIONS[0]][0]["row"])
    specs = catalog(anchor, ACTIONS[0])
    prior, lib, _ = prepare_old(lab, specs[old], start + 600, old=True)
    assert prior["module"]
    hist = {}
    for slot, (w, t) in enumerate(CANDIDATES):
        spi = bind(specs[t], w)
        hist[spi.spi_id] = [
            train(lab, spi, start + 1200 + 600 * (4 * slot + j))[0] for j in range(4)
        ]
    pred, _ = estimate({key: [record(z) for z in seq] for key, seq in hist.items()})
    forecasts = {m: {key: asdict(f) for key, f in z.items()} for m, z in pred.items()}
    ids = {t: (s if t == old else bind(s, k)).spi_id for t, s in specs.items()}
    windows = {}
    for h in HIST:
        opts, extra = menu(
            graphs(rows[h]), p["ref"], lib, specs, ACTIONS if h == "natural" else WOODS
        )
        if h != "natural":
            assert set(opts) == {"table", "furnace"} and all(
                set(o) == set(WOODS) for o in opts.values()
            )
            for a in WOODS:
                assert (
                    opts[old][a]["bits"] < opts[MATERIALS[1 - r % 2]][a]["bits"]
                ) == (h == "alpha")
        choices = {}
        for arm in ARMS:
            tic = time.perf_counter_ns()
            choice = select(arm, opts, old, ids, forecasts, start + 900)
            choice["ns"] = (
                time.perf_counter_ns() - tic + (extra if arm == "brier" else 0)
            )
            choices[arm] = choice
        windows[h] = dict(options=opts, choices=choices)
    return dict(
        p=p, rows=rows, prior=prior, history=hist, forecasts=forecasts, windows=windows
    )


def script_spec(anchor, t):
    q = Questions(BANK, anchor, target=goal(ACTIONS[0]), scope=SCOPE)
    d = next(d for d in q.demands() if d.change.subject == t)
    (s,) = plan(d, STATE, BANK, [], [RULE]).proposals
    return s


def scripted(lab, spi, start):
    checks = []
    for j in range(12):
        seed = start + j
        assert lab.reset(seed) == STATE
        hit = lab.position(spi.implementation_contract)
        assert len(lab.log) == 1
        checks.append(dict(seed=seed, hit=hit, step=lab.log[0]))
    hits = sum(v["hit"] for v in checks)
    mod = InMemoryQualifiedSkillLibrary(RULE, GATE).qualify(spi, SCRIPT, hits, hits, 12)
    return dict(
        spi=spi.spi_id,
        start=start,
        checks=checks,
        practice=[],
        module=asdict(mod) if mod else None,
    )


def route(t, arm, old):
    return (
        "pause"
        if t is None
        else "reuse" if t == old else "script" if arm == "script" else "develop"
    )


def distribution(qs, states):
    return {
        a: [q.graph.probability(state(s)) for s in states[a]] for a, q in qs.items()
    }


def update(gs, t, probes):
    for a, b in probes.items():
        if b["trial"] is not None:
            q = gs[a]
            d = next(d for d in q.demands() if d.change.subject == t)
            assert q.update(
                d, KnowledgeEvidence(**b["control"]), KnowledgeEvidence(**b["trial"])
            )


def execute(lab, r, locked, exam):
    old, k = locked["p"]["old"], locked["p"]["k"]
    anchor = KnowledgeEvidence(**locked["rows"]["natural"][ACTIONS[0]][0]["row"])
    specs = catalog(anchor, ACTIONS[0])
    # Matched potential trajectories. Only selected actions enter each posterior.
    paths = {}
    for i, t in enumerate(MATERIALS):
        for mode in ["reuse"] if t == old else ["develop", "script"]:
            start = base(r) + 30000 + 1200 * i + 600 * int(mode == "script")
            if mode == "reuse":
                spi = specs[t]
                run = locked["prior"]
                policy = Position(run["start"])
                policy.order = run["order"]
            elif mode == "develop":
                spi = bind(specs[t], k)
                run, policy = train(lab, spi, start)
            else:
                spi = script_spec(anchor, t)
                run, policy = scripted(lab, spi, start), None
            module = run["module"]
            probes = {}
            if module:
                assert module["policy_ref"] == (
                    SCRIPT if policy is None else digest(policy.order)
                )
                assert module["spi_id"] == spi.spi_id and module[
                    "experience_summary"
                ] == dict(samples=12, successes=12)
                assert digest(module["implementation_contract"]) == digest(
                    asdict(spi.implementation_contract)
                )
                for j, a in enumerate(ACTIONS):
                    seed = schedule(start, k, 28, j)
                    assert seed // 4 % 3 < k
                    probes[a] = pair(lab, spi, seed, a, policy)
            paths[mode + "/" + t] = dict(
                spi=asdict(spi), run=run if mode != "reuse" else None, probes=probes
            )
    out = {}
    for h, w in locked["windows"].items():
        before = distribution(graphs(locked["rows"][h]), exam)
        results = {}
        for arm, bid in w["choices"].items():
            t = bid["target"]
            mode = route(t, arm, old)
            paid = valid = 0
            failed = False
            gs = graphs(locked["rows"][h])
            if t is not None:
                path = paths[mode + "/" + t]
                run = path["run"]
                if run:
                    paid = len(run["practice"]) + len(run["checks"])
                    failed = not run["module"]
                if not failed:
                    probes = {a: path["probes"][a] for a in w["options"][t]}
                    paid += sum(
                        len(row["control_steps"]) + len(row["trial_steps"])
                        for row in probes.values()
                    )
                    valid = sum(row["trial"] is not None for row in probes.values())
                    update(gs, t, probes)
                assert paid <= bid["bids"][t]["cap"] <= BUDGET
            after = distribution(gs, exam)
            assert valid or before == after
            results[arm] = dict(
                target=t, mode=mode, steps=paid, valid=valid, failed=failed, after=after
            )
        out[h] = dict(before=before, results=results)
    return dict(paths=paths, windows=out)


def labels(lab, r, exam):
    return {
        a: [
            lab.response(base(r) + 60000 + 20 * i + j, a, s)
            for j, s in enumerate(exam[a])
        ]
        for i, a in enumerate(ACTIONS)
    }


def main(folder, stage, hashes):
    stages = ("split", "choose", "predict", "labels")
    if not __debug__ or len(hashes) != stages.index(stage):
        raise ValueError("enabled assertions and prior stage hashes required")
    out = folder / stage
    out.mkdir()

    # Choice process receives only public split. Labels need no predicted values.
    def read(name, part="records"):
        return load_checked(
            folder / name / (part + ".json"), hashes[stages.index(name)]
        )

    tic = time.monotonic()
    if stage == "split":
        public, exam = zip(*(identities(r) for r in ROOTS))
        dump(out / "public.json", public)
        dump(out / "exam.json", exam)
        return
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    lab = FixtureLab(
        create(out, WORLD), install, step, engine.Textures(constants.root / "assets")
    )
    assert tuple(lab.actions) == ACTIONS
    if stage == "choose":
        public = read("split", "public")
    else:
        exam = read("split", "exam")
        if stage == "predict":
            locked = read("choose")["roots"]
    roots = []
    for r in ROOTS:
        if stage == "choose":
            row = choose(lab, r, public[r])
        elif stage == "predict":
            row = execute(lab, r, locked[r], exam[r])
        else:
            row = labels(lab, r, exam[r])
        roots.append(row)
        print(stage, r, lab.steps, flush=True)
    dump(out / "records.json", dict(bound=hashes, roots=roots))
    dump(
        out / "runtime.json",
        dict(
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            world=WORLD,
            device="cpu",
            seconds=time.monotonic() - tic,
            steps=lab.steps,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
