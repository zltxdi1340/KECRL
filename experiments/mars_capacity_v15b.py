"""Paired development study of marginal library reachability under a one-step budget."""

from dataclasses import asdict
from itertools import combinations
import json, sys, time
from pathlib import Path
from experiments.mars_growth_v14 import (
    Agent,
    TARGETS,
    ACTIONS,
    STATE,
    SCOPE,
    PRICE,
    WEIGHT,
    EPS,
    base,
    forecast,
    attempt,
    policy,
    init_lab,
    response,
    single,
    digest,
    dump,
    schedule,
    torch,
    np,
)
from src.algorithms.library_capacity import TransitionPanel
from src.capabilities import facts
from src.skills.contracts import TransitionRequest
from src.skills.intervention_spi import instantiate

ROOTS = range(100, 124)
ARMS = ("library", "zero", "flat", "previous", "brier", "all", "script")
GROUPS = (TARGETS[:3], TARGETS[3:])
TASKS = tuple((t,) for t in TARGETS) + tuple(
    pair for g in GROUPS for pair in combinations(g, 2)
)
PANEL = TransitionPanel(TASKS, (1 / 12,) * 12)


def bids_for(arm, options, modules, left, seed):
    if arm not in ARMS:
        raise ValueError("unknown selector")
    estimates = {t: 1.0 for t in modules}
    bids = {}
    for t, o in options.items():
        n = len(o["questions"])
        old = o["reuse"]
        assert old == (t in modules)
        script = o["script"]
        fixed = 0 if old else 12 if script else 16
        if fixed + 3 * n > left:
            continue
        q, legacy = (1.0, 0.0) if old or script else forecast(o["hist"])
        extra = PANEL.gain(estimates, t, 1.0, q)
        bonus = {
            "library": extra,
            "flat": 0.0 if old else q / 6,
            "script": extra,
            "previous": legacy,
        }.get(arm, 0.0)
        cost = fixed + q * 3 * n
        bits = sum(v["bits"] for v in o["questions"].values())
        value = q * bits + WEIGHT * bonus - PRICE * cost
        if arm == "brier":
            value = q * sum(v["gain"] for v in o["questions"].values())
        if arm == "all":
            value = 1 if old else 2 + 1 / (1 + len(o["hist"]))
        bids[t] = dict(
            q=q,
            legacy=legacy,
            extra=extra,
            bonus=bonus,
            cost=cost,
            cap=fixed + 3 * n,
            value=value,
        )
    peak = max([0.0] + [v["value"] for v in bids.values()])
    tied = [t for t, b in bids.items() if b["value"] > EPS and b["value"] >= peak - EPS]
    return (
        min(tied, key=lambda t: (bids[t]["cost"], digest([seed, t])), default=None),
        bids,
    )


def request_for(t, tpl):
    c = next(k for k in STATE if k.subject == t)
    req = TransitionRequest(
        facts(STATE),
        c.fact(False),
        {},
        {"scope": SCOPE},
        dict(
            p_start=(),
            p_hold=(),
            preserve=facts({k: v for k, v in STATE.items() if k != c}),
            mechanism=None,
            required=facts({**STATE, c: False}),
            purpose="independent_transition",
        ),
    )
    (spi,) = [s for template in tpl if (s := instantiate(template, req)) is not None]
    return spi


class CapacityAgent(Agent):
    def __init__(self, arm, r):
        super().__init__(arm, r)

    def menu(self, reference):
        opts, demands = super().menu(reference)
        # Empty question lists are legitimate capability goals, never knowledge evidence.
        for t in TARGETS:
            if t in opts or t in self.modules:
                continue
            if t not in self.specs:
                self.specs[t] = request_for(t, self.tpl)
            spi = self.specs[t]
            opts[t] = dict(
                spi=spi.spi_id,
                reuse=False,
                script=spi.program_spec["program"] == "visible_v10",
                hist=list(self.hist[t]),
                questions={},
            )
        return opts, demands

    def act(self, lab, reference, left):
        opts, demands = self.menu(reference)
        t, bids = bids_for(self.arm, opts, self.modules, left, self.seed)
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


def snapshots(lab, arm, r, public):
    agent = CapacityAgent(arm, r)
    assert not (
        agent.gs or agent.policies or agent.modules or agent.hist or agent.specs
    )
    return [agent.wave(lab, public, w) for w in range(3)]


def execute_panel(lab, r, arm, waves):
    policies = {}
    result = []
    for w, record in enumerate(waves):
        for d in record["decisions"]:
            if d.get("run", {}).get("module"):
                t = d["target"]
                spi = request_for(t, CapacityAgent(arm, r).tpl)
                assert spi.spi_id == d["run"]["module"]["spi_id"] and t not in policies
                pol = None
                if d["run"]["order"] is not None:
                    pol = policy(spi, 0)
                    pol.order = d["run"]["order"]
                assert d["run"]["module"]["policy_ref"] == (
                    digest(pol.order) if pol else "visible_v10"
                )
                policies[t] = (spi, pol)
        assert sorted(policies) == record["modules"]
        rows = []
        for i, g in enumerate(TASKS):
            # One dispatch, chosen by a fixed priority before checking success.
            t = next((v for v in g if v in policies), None)
            runs = (
                []
                if t is None
                else [
                    single(lab, *policies[t], base(r) + 200000 + 900 * w + 18 * i + j)
                    for j in range(9)
                ]
            )
            rows.append(dict(target=t, runs=runs))
        result.append(rows)
    return result


def main(root, stage, r):
    start = time.monotonic()
    torch.set_num_threads(1)
    folder = root / stage / str(r)
    lab = init_lab(folder)
    if stage == "learn":
        p = json.loads((root / "public.json").read_bytes())[str(r)]
        data = {arm: snapshots(lab, arm, r, p) for arm in ARMS}
    elif stage == "evaluate":
        exam = json.loads((root / "exam.json").read_bytes())[str(r)]
        x = json.loads((root / f"learn/{r}/records.json").read_bytes())
        panel = {a: execute_panel(lab, r, a, x["data"][a]) for a in ARMS}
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
            seconds=time.monotonic() - start,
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
    folder, stage = Path(sys.argv[1]), sys.argv[2]
    if stage == "split":
        draws = {r: schedule(r) for r in ROOTS}
        for i, name in enumerate(("public", "exam")):
            dump(folder / (name + ".json"), {str(r): s[i] for r, s in draws.items()})
    else:
        assert int(sys.argv[3]) in ROOTS
        main(folder, stage, int(sys.argv[3]))
