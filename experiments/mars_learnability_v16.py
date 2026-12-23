"""Paired, prequential qualification forecasts and matched Mars decision streams."""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from random import Random
import json, sys, time
from src.algorithms.skill_learnability import SearchProfile, forecasts, METHODS
from src.skills.mars_workshop_v14 import templates
from experiments.mars_capacity_v15b import (
    CapacityAgent,
    TARGETS,
    ACTIONS,
    SCOPE,
    PRICE,
    WEIGHT,
    EPS,
    PANEL,
    base,
    attempt,
    policy,
    init_lab,
    response,
    single,
    digest,
    dump,
    schedule,
    request_for,
    execute_panel,
    torch,
    np,
)

PANEL_ROOTS = range(200, 248)
LIVE_ROOTS = range(300, 324)
PROFILES = {
    t.spt_id: SearchProfile(contexts)
    for t, contexts in zip(
        templates(), (((4, 2, 6), (4, 1, 3), (4, 1, 3)), ((3, 4, 12),)), strict=True
    )
}
FAMILY = {
    target: t.spt_id for t in templates() for target in t.static_schema["subjects"]
}


def order(r):
    rng = Random(base(r) + 700000)
    return [rng.sample(TARGETS, len(TARGETS)) for _ in range(3)]


def trial_panel(lab, r, record):
    """An exogenous permutation probes all six, with no policy-driven censoring."""
    agent = CapacityAgent("library", r)
    hist = defaultdict(list)
    for depth, targets in enumerate(order(r)):
        for t in targets:
            if t in agent.modules:
                continue
            assert len(hist[t]) == depth
            pred = forecasts(t, FAMILY, hist, PROFILES)
            prior = PROFILES[FAMILY[t]]
            curve = [prior.probability(tuple(hist[t]), k) for k in (1, 2, 3)]
            # Commit the forecast before allocating a Policy or taking the next step.
            record(dict(kind="prediction", target=t, depth=depth, q=pred, curve=curve))
            spi = request_for(t, agent.tpl)
            offset = base(r) + 9000 * (1 + TARGETS.index(t))
            if t not in agent.policies:
                agent.policies[t] = policy(spi, offset)
            run = attempt(
                lab, spi, agent.libs[spi.spt_id], agent.policies[t], offset + 90 * depth
            )
            hist[t].append(run["hits"])
            if run["module"]:
                agent.modules[t] = run["module"]
            record(dict(kind="outcome", target=t, depth=depth, run=run))
    assert set(hist) == set(TARGETS)


def select(method, opts, modules, history, left, seed):
    ready = dict.fromkeys(modules, 1.0)
    bids = {}
    for t, o in opts.items():
        old = t in modules
        assert o["reuse"] == old and not o["script"]
        f = 0 if old else 16
        n = len(o["questions"])
        if f + 3 * n > left:
            continue
        pred = None if old else forecasts(t, FAMILY, history, PROFILES)
        q = 1.0 if old else pred[method]
        extra = PANEL.gain(ready, t, 1.0, q)
        bits = sum(v["bits"] for v in o["questions"].values())
        cost = f + 3 * q * n
        value = q * bits + WEIGHT * extra - PRICE * cost
        bids[t] = dict(
            q=q, alternatives=pred, extra=extra, cap=f + 3 * n, cost=cost, value=value
        )
    top = max([0.0] + [v["value"] for v in bids.values()])
    valid = [t for t, v in bids.items() if v["value"] > EPS and v["value"] >= top - EPS]
    return (
        min(valid, key=lambda t: (bids[t]["cost"], digest([seed, t])), default=None),
        bids,
    )


class LearningAgent(CapacityAgent):
    def __init__(self, method, r, record):
        super().__init__("library", r)
        self.method = method
        self.record = record

    def act(self, lab, reference, left):
        opts, demands = self.menu(reference)
        t, bids = select(self.method, opts, self.modules, self.hist, left, self.seed)
        z = dict(
            turn=self.turn, left=left, target=t, options=opts, bids=bids, probes={}
        )
        self.record(dict(method=self.method, turn=self.turn, target=t, bids=bids))
        self.turn += 1
        if t is None:
            return z
        spi = self.specs[t]
        assert spi.spt_id == FAMILY[t]
        lib = self.libs[spi.spt_id]
        offset = self.seed + 9000 * (1 + TARGETS.index(t))
        if t not in self.modules:
            n = len(self.hist[t])
            if t not in self.policies:
                self.policies[t] = policy(spi, offset)
            run = attempt(lab, spi, lib, self.policies[t], offset + 90 * n)
            self.hist[t].append(run["hits"])
            z["run"] = run
            if not run["module"]:
                return z
            self.modules[t] = lib.modules[run["module"]["module_id"]]
        pol = self.policies[t]
        module = self.modules[t]
        assert module.policy_ref == digest(pol.order) and module.spi_id == spi.spi_id
        for a in opts[t]["questions"]:
            d = demands[t, a]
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


def main(root, stage, r):
    tic = time.monotonic()
    torch.set_num_threads(1)
    folder = root / stage / str(r)
    lab = init_lab(folder)
    if stage in ("panel", "learn"):
        with (folder / "events.jsonl").open("x") as f:

            def record(row):
                print(
                    json.dumps(row, sort_keys=True, allow_nan=False), file=f, flush=True
                )

            data = {}
            if stage == "panel":
                trial_panel(lab, r, record)
                data["order"] = order(r)
            else:
                p = json.loads((root / "public.json").read_bytes())[str(r)]
                for method in METHODS:
                    a = LearningAgent(method, r, record)
                    assert not (a.gs or a.policies or a.modules or a.hist or a.specs)
                    data[method] = [a.wave(lab, p, w) for w in range(3)]
    elif stage == "evaluate":
        exam = json.loads((root / "exam.json").read_bytes())[str(r)]
        x = json.loads((root / f"learn/{r}/records.json").read_bytes())
        panel = {a: execute_panel(lab, r, a, x["data"][a]) for a in METHODS}
        labels = {
            a: [
                response(lab, a, base(r) + 100000 + 100 * i + j, s)[1]
                for j, s in enumerate(exam[a])
            ]
            for i, a in enumerate(ACTIONS)
        }
        data = dict(panel=panel, labels=labels)
    else:
        raise ValueError("unknown stage")
    dump(
        folder / "records.json",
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
    print(stage, r, lab.steps, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    root, stage = Path(sys.argv[1]), sys.argv[2]
    if stage == "split":
        draws = {r: schedule(r) for r in LIVE_ROOTS}
        for i, name in enumerate(("public", "exam")):
            dump(root / (name + ".json"), {str(r): s[i] for r, s in draws.items()})
    else:
        r = int(sys.argv[3])
        assert r in (PANEL_ROOTS if stage == "panel" else LIVE_ROOTS)
        main(root, stage, r)
