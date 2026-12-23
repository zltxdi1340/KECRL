"""Cold-start development stream. No new action or qualification before a demand."""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random
import json, sys, time
import numpy as np
import torch
from experiments.mars_decision_v11 import (
    create,
    install,
    step,
    engine,
    constants,
    desired,
    digest,
    dump,
    STATE,
    GATE,
    PRICE,
    WEIGHT,
    WORLD,
)
from experiments.mars_matrix_v13 import ACTIONS, KEY, UNIT, reduction, EPS
from src.environments.mars_workshop_v14 import Workshop, SCOPE
from src.environments.mars_schema_v10 import goal, movement, MATERIALS
from src.skills.mars_workshop_v14 import templates, policy
from src.skills.models import InMemoryQualifiedSkillLibrary
from src.knowledge.intervention_goals import Questions
from src.knowledge.contracts import InMemoryKnowledgeBank
from src.planning.intervention import plan
from itertools import combinations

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
    "all",
    "move_only",
    "place_only",
)
ROOTS = 24
CAP = 78
TARGETS = (*MATERIALS, "wood", "stone", "iron")


def base(r):
    return 1400000001 + r * 900000


def schedule(r):
    rng = Random(base(r))
    order = rng.sample(ACTIONS, 6)
    exposure, ref, hold = {}, {}, {}
    for a in ACTIONS:
        exposure[a] = [[]] + [[t for t in KEY if rng.random() > 0.7] for _ in range(2)]
        ref[a], hold[a] = [], []
        for k, m in ((2, 6), (3, 5), (4, 5)):
            pool = [list(z) for z in combinations(KEY, k) if list(z) not in exposure[a]]
            sample = rng.sample(pool, 2 * m)
            ref[a] += sample[:m]
            hold[a] += sample[m:]
    return dict(order=order, exposure=exposure, ref=ref), hold


def init_lab(out):
    out.mkdir()
    lab = Workshop(
        create(out, WORLD), install, step, engine.Textures(constants.root / "assets")
    )
    assert tuple(lab.actions) == ACTIONS
    return lab


def response(lab, a, seed, missing):
    lab.reset(seed, missing)
    ev = lab.craft(a)
    return ev, dict(row=asdict(ev), log=lab.log, seed=seed)


def forecast(history):
    q = (1 + sum(h == 12 for h in history)) / (len(history) + 2)
    d = (history[-1] - history[-2]) / 12 if len(history) >= 2 else 0.0
    return q, d


def rank(arm, options, left, seed, turn):
    bids = {}
    for t, o in options.items():
        hist = o["hist"]
        reuse = o["reuse"]
        script = o["script"]
        n = len(o["questions"])
        f = 0 if reuse else 12 if script else 16
        if f + 3 * n > left or (arm == "reuse" and not reuse):
            continue
        q, d = (1, 0) if reuse or script else forecast(hist)
        cost = f + 3 * n * q
        info = sum(v["bits"] for v in o["questions"].values())
        if arm == "count":
            info = n * UNIT
        if arm == "rule":
            info = sum(v["rule"] for v in o["questions"].values())
        score = q * info + WEIGHT * d - PRICE * cost
        if arm == "coverage":
            score = q * n
        elif arm == "brier":
            score = q * sum(v["gain"] for v in o["questions"].values())
        elif arm == "progress":
            score = 0 if reuse else 1 if len(hist) < 2 else abs(d)
        elif arm == "all":
            score = 1 if reuse else 2 + 1 / (1 + len(hist))
        elif arm == "random":
            score = 1
        bids[t] = dict(value=score, cost=cost, cap=f + 3 * n, q=q, d=d)
    top = max([0.0] + [v["value"] for v in bids.values()])
    tied = sorted(
        t for t, v in bids.items() if v["value"] > EPS and v["value"] >= top - EPS
    )
    if arm == "random" and tied:
        win = Random(seed + turn).choice(tied)
    else:
        win = min(
            tied, key=lambda t: (bids[t]["cost"], digest([seed, t])), default=None
        )
    return win, bids


def single(lab, spi, pol, seed):
    assert lab.reset(seed) == STATE
    req = desired(spi)
    t = spi.parameter_binding["goal"].get(
        "object", spi.parameter_binding["goal"].get("item")
    )
    if pol is None:
        ctx, act = "script", movement(lab.visible(), req)
    else:
        ctx, act = pol.choose(lab.visible(), t)
    assert act is not None
    lab.act(act)
    seen = lab.read()
    return dict(
        seed=seed,
        hit=seen == req,
        context=ctx,
        action=act,
        missing=sorted(p.subject for p, v in seen.items() if not v),
        step=lab.log[0],
    )


def attempt(lab, spi, lib, pol, seed):
    practice = []
    if pol is not None:
        for j in range(4):
            row = single(lab, spi, pol, seed + 3 * j + j % 3)
            pol.update(row["context"], row["hit"])
            practice.append(row)
    frozen = digest(pol.order) if pol is not None else "visible_v10"
    checks = [single(lab, spi, pol, seed + 18 + j) for j in range(12)]
    assert pol is None or frozen == digest(pol.order)
    hits = sum(z["hit"] for z in checks)
    module = lib.qualify(spi, frozen, hits, hits, len(checks))
    return dict(
        practice=practice,
        checks=checks,
        hits=hits,
        module=asdict(module) if module else None,
        order=json.loads(json.dumps(pol.order)) if pol else None,
    )


class Agent:
    def __init__(self, arm, r):
        self.arm, self.seed = arm, base(r)
        self.bank = InMemoryKnowledgeBank()
        self.gs = {}
        self.hist = defaultdict(list)
        self.policies = {}
        self.specs = {}
        self.tpl = tuple(
            t
            for i, t in enumerate(templates(arm == "script"))
            if not (arm == "place_only" and i == 0 or arm == "move_only" and i == 1)
        )
        self.libs = {t.spt_id: InMemoryQualifiedSkillLibrary(t, GATE) for t in self.tpl}
        self.modules = {}
        self.turn = 0

    def menu(self, reference):
        opts, demands = {}, {}
        for a, q in self.gs.items():
            g = q.graph
            known = {k for k, w in g.edges().items() if w >= 1 - EPS}
            misses = {g.base - x for x, y in g.history if not y and not known - x}
            for d in q.demands():
                p = plan(d, STATE, self.bank, self.libs.values(), self.tpl)
                if p.status == "deferred":
                    assert not any(
                        d.change.subject in x.static_schema["subjects"]
                        for x in self.tpl
                    )
                    continue
                (s,) = p.steps
                t = d.change.subject
                if s.module_id:
                    assert self.modules[t].module_id == s.module_id
                else:
                    assert t not in self.modules
                    spi = self.specs.setdefault(t, s.candidate)
                    assert spi.spi_id == s.candidate.spi_id
                spi = self.specs[t]
                o = opts.setdefault(
                    t,
                    dict(
                        spi=spi.spi_id,
                        reuse=t in self.modules,
                        script=spi.program_spec["program"] == "visible_v10",
                        hist=list(self.hist[t]),
                        questions={},
                    ),
                )
                key = d.change.key
                gain = (
                    reduction(g, key, reference[a]) / len(self.gs)
                    if self.arm == "brier"
                    else 0.0
                )
                o["questions"][a] = dict(
                    bits=d.bits,
                    gain=gain,
                    weight=1 / (1 + sum(key in z for z in misses)),
                )
                demands[t, a] = d
        vals = [v for o in opts.values() for v in o["questions"].values()]
        for v in vals:
            v["rule"] = v["weight"] * len(vals) * UNIT / sum(k["weight"] for k in vals)
        return opts, demands

    def act(self, lab, reference, left):
        opts, demands = self.menu(reference)
        t, bids = rank(self.arm, opts, left, self.seed, self.turn)
        z = dict(
            turn=self.turn, left=left, target=t, options=opts, bids=bids, probes={}
        )
        self.turn += 1
        if t is None:
            return z
        spi = self.specs[t]
        lib = self.libs[spi.spt_id]
        offset = self.seed + 9000 * (1 + TARGETS.index(t))
        if t not in self.modules:
            n = len(self.hist[t])
            if t not in self.policies:
                self.policies[t] = None if opts[t]["script"] else policy(spi, offset)
            run = attempt(lab, spi, lib, self.policies[t], offset + 90 * n)
            self.hist[t].append(run["hits"])
            z["run"] = run
            if not run["module"]:
                return z
            self.modules[t] = lib.modules[run["module"]["module_id"]]
        pol = self.policies[t]
        module = self.modules[t]
        assert (
            module.policy_ref == (digest(pol.order) if pol else "visible_v10")
            and module.spi_id == spi.spi_id
        )
        for a in opts[t]["questions"]:
            d = demands[t, a]
            # Separate selection time from the physical pairing identity.
            seed = offset + 4500 + 100 * ACTIONS.index(a)
            ctrl, c_log = response(lab, a, seed, [])
            move = single(lab, spi, pol, seed)
            trial = None
            if move["hit"]:
                trial = lab.craft(a, d.change)
                assert self.gs[a].update(d, ctrl, trial)
            z["probes"][a] = dict(
                control=c_log,
                move=move,
                trial=asdict(trial) if trial else None,
                steps=lab.log,
            )
        return z

    def wave(self, lab, public, w):
        start = lab.steps
        incoming = {}
        for a in public["order"][2 * w : 2 * w + 2]:
            assert a not in self.gs
            incoming[a] = []
            for j, s in enumerate(public["exposure"][a]):
                ev, row = response(lab, a, self.seed + 100 * ACTIONS.index(a) + j, s)
                if not j:
                    self.gs[a] = Questions(self.bank, ev, target=goal(a), scope=SCOPE)
                else:
                    self.gs[a].ingest(ev)
                incoming[a].append(row)
        decisions = []
        while lab.steps - start < CAP:
            before = lab.steps
            z = self.act(lab, public["ref"], CAP - (before - start))
            z["paid"] = lab.steps - before
            decisions.append(z)
            if z["target"] is None:
                break
            assert 0 < z["paid"] <= z["bids"][z["target"]]["cap"] <= z["left"]
        return dict(
            incoming=incoming,
            decisions=decisions,
            steps=lab.steps - start,
            modules=sorted(self.modules),
            specs={t: asdict(s) for t, s in self.specs.items()},
            # Entire predictive cube, independent of hidden assessment identities.
            predictions={a: cube(q.graph) for a, q in self.gs.items()},
        )


def cube(g):
    g.edges()
    mass = np.zeros(512)
    for h, w in zip(g._models, g.belief.mass, strict=True):
        mass[sum(1 << j for j, k in enumerate(KEY.values()) if k in h)] += w
    for j in range(9):
        step = 1 << j
        group = mass.reshape(-1, 2 * step)
        group[:, step:] += group[:, :step]
    return mass.tolist()


def main(root, phase, r):
    assert __debug__ and phase in ("learn", "labels")
    tic = time.monotonic()
    torch.set_num_threads(1)
    lab = init_lab(root / phase / str(r))
    if phase == "learn":
        public = json.loads((root / "public.json").read_bytes())[r]
        data = {}
        for arm in ARMS:
            agent = Agent(arm, r)
            assert not (
                agent.gs or agent.policies or agent.hist or agent.modules or agent.specs
            )
            data[arm] = [agent.wave(lab, public, w) for w in range(3)]
    else:
        exam = json.loads((root / "exam.json").read_bytes())[r]
        data = {
            a: [
                response(lab, a, base(r) + 100000 + 100 * i + j, s)[1]
                for j, s in enumerate(exam[a])
            ]
            for i, a in enumerate(ACTIONS)
        }
    dump(
        root / phase / str(r) / "records.json",
        dict(
            r=r,
            data=data,
            steps=lab.steps,
            seconds=time.monotonic() - tic,
            python=sys.version,
            device="cpu",
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    print(phase, r, lab.steps, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    root, phase = Path(sys.argv[1]), sys.argv[2]
    if phase == "split":
        public, exam = zip(*(schedule(r) for r in range(ROOTS)))
        dump(root / "public.json", public)
        dump(root / "exam.json", exam)
    else:
        main(root, phase, int(sys.argv[3]))
