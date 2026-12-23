"""Mars decision diagnostic. Stage two may only run against a bound decision file."""

from dataclasses import asdict
from hashlib import sha256
from itertools import permutations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

from src.algorithms.skill_investment import Record, Offer, decide
from src.capabilities import Capability, condition
from src.environments.mars_schema_v10 import MovementLab, goal, SCOPE, MATERIALS, INPUTS
from src.knowledge.contracts import InMemoryKnowledgeBank, KnowledgeEvidence
from src.knowledge.intervention_goals import Questions
from src.planning.intervention import plan
from src.skills.models import QualificationConfig, InMemoryQualifiedSkillLibrary
from src.skills.intervention_spi import family
from src.skills.mars_position_v11 import Position
from experiments.mars_evolve_v5 import (
    WORLD,
    create,
    engine,
    constants,
    step,
    install,
    dump,
)

HISTORIES = (
    (4, 1, 1),
    (1, 4, 1),
    (1, 1, 4),
    (1, 5, 1),
    (1, 1, 5),
    (1, 3, 1),
    (0, 1, 1),
    (0, 0, 0),
)
ROLES = tuple(permutations(MATERIALS)) * 2
BANK = InMemoryKnowledgeBank()
TEMPLATE = family(
    "learn_position",
    SCOPE,
    "nearby",
    [False],
    MATERIALS,
    direct=True,
    program="rotation_bandit_v11",
    cap=1,
)
GATE = QualificationConfig(
    min_samples=12, success_threshold=1.0, contract_threshold=1.0
)
STATE = {p: True for p in INPUTS}
BUDGET = 36
PRICE = 0.045
WEIGHT = 0.4


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def catalog(reference, action):
    graph = Questions(BANK, reference, target=goal(action), scope=SCOPE)
    rows = {}
    for d in graph.demands():
        path = plan(d, STATE, BANK, [], [TEMPLATE])
        if path.status == "candidate":
            (spi,) = path.proposals
            rows[d.change.subject] = spi
    assert set(rows) == set(MATERIALS)
    return rows


def desired(spi):
    c = spi.implementation_contract
    facts = dict(
        map(condition, (*c.hold_capabilities, *c.declared_output_capabilities))
    )
    if set(facts) != set(STATE) or sum(facts.values()) != 8:
        raise ValueError("invalid positioning contract")
    return facts


def observe(lab, policy, target, req, seed):
    assert lab.reset(seed) == STATE
    context, act = policy.choose(lab.sensor._visible(lab.frame), target)
    lab.act(act)
    seen = lab.read()
    return dict(
        seed=seed,
        context=context,
        hit=seen == req,
        observed={p.key: v for p, v in seen.items()},
        step=lab.log[0],
    )


def train(lab, spi, start, old=False):
    target = spi.parameter_binding["goal"]["object"]
    req = desired(spi)
    p = Position(start)
    pre = [] if old else [observe(lab, p, target, req, start + i) for i in range(12)]
    history = []
    for rep in range(3 if old else 2):
        for i in range(3):
            row = observe(lab, p, target, req, start + 12 + rep + i * 4)
            p.update(row["context"], row["hit"])
            history.append(row)
    binding = digest(p.order)
    checks = [observe(lab, p, target, req, start + 24 + i) for i in range(12)]
    assert binding == digest(p.order)
    hits = sum(row["hit"] for row in checks)
    lib = InMemoryQualifiedSkillLibrary(TEMPLATE, GATE)
    mod = lib.qualify(spi, binding, hits, hits, len(checks))
    return (
        dict(
            spi=spi.spi_id,
            start=start,
            pre=pre,
            practice=history,
            checks=checks,
            order=p.order,
            module=asdict(mod) if mod else None,
        ),
        lib,
        p,
    )


def record(trial):
    return Record(
        sum(r["hit"] for r in trial["pre"]), sum(r["hit"] for r in trial["checks"]), 12
    )


def pair(lab, spi, seed, action, policy=None):
    change = Capability.parse(
        {k: v for k, v in spi.parameter_binding["goal"].items() if k != "value"}
    )
    assert lab.reset(seed) == STATE
    ctrl = lab.craft(action)
    assert ctrl.after_state[goal(action).key]
    c_log = lab.log
    if policy is None:
        assert lab.reset(seed) == STATE and lab.position(spi.implementation_contract)
    else:
        observe(lab, policy, change.subject, desired(spi), seed)
    seen = lab.read()
    trial = None
    if seen == desired(spi):
        trial = asdict(lab.craft(action, change))
    return dict(
        seed=seed,
        action=action,
        target=change.subject,
        control=asdict(ctrl),
        control_steps=c_log,
        observed={p.key: v for p, v in seen.items()},
        trial=trial,
        trial_steps=lab.log,
    )


def partition(archive, roles, gaps, r):
    first = [
        i
        for i, row in enumerate(archive[:18])
        if (i % 6 - r) % 6 >= gaps[roles.index(row["target"])]
    ]
    return first + [18 + i for i in first[: 18 - len(first)]]


def evidence_graph(action, ref, history):
    q = Questions(BANK, KnowledgeEvidence(**ref), target=goal(action), scope=SCOPE)
    for row in history:
        if row["action"] != action:
            continue
        c = Capability("nearby", row["target"])
        a, b = KnowledgeEvidence(**row["control"]), KnowledgeEvidence(**row["trial"])
        assert (
            a.before_state == ref["before_state"]
            and a.after_state == ref["after_state"]
        )
        assert (
            a.intervention_metadata["base_id"]
            == b.intervention_metadata["base_id"]
            == f'{row["seed"]}/{action}'
        )
        assert b.intervention_metadata["removed"] == c.key and b.before_state == {
            **a.before_state,
            c.key: False,
        }
        q.ingest(a)
        q.ingest(b)
    return q


def opportunities(refs, history, lib, spis):
    menus = {}
    pending = 0
    for action, ref in refs.items():
        q = evidence_graph(action, ref, history)
        for d in q.demands():
            path = plan(d, STATE, BANK, [lib], [TEMPLATE])
            if path.status == "deferred":
                assert d.change.name == "inventory_at_least"
                pending += 1
                continue
            (s,) = path.steps
            target = d.change.subject
            spi = spis[target].spi_id
            assert (
                lib.modules[s.module_id].spi_id if s.module_id else s.candidate.spi_id
            ) == spi
            entry = menus.setdefault(
                target, dict(spi=spi, module=s.module_id, questions=[])
            )
            assert entry["module"] == s.module_id
            entry["questions"].append((action, d.bits))
    return menus, pending


def rank(menus, panel):
    offers = []
    for target, entry in menus.items():
        used = entry["module"] is not None
        offers.append(
            Offer(
                entry["spi"],
                entry["module"],
                tuple(entry["questions"]),
                0 if used else 6,
                0 if used else 12,
                () if used else tuple(map(record, panel[target])),
            )
        )
    win, bids = decide(offers, BUDGET, price=PRICE, skill_weight=WEIGHT)
    selected = next((k for k, v in menus.items() if win and v["spi"] == win.spi), None)
    return dict(
        mode=win.mode if win else "pause",
        target=selected,
        bids={k: asdict(bids[v["spi"]]) for k, v in menus.items()},
    )


def choose_stage(lab):
    assert lab.reset(995000000) == STATE
    anchor = lab.craft(lab.actions[0])
    spis = catalog(anchor, lab.actions[0])
    panels = [
        {
            target: [
                train(lab, spis[target], 995010000 + 10000 * j + 1000 * i + 60 * k)[0]
                for k in range(8)
            ]
            for i, target in enumerate(MATERIALS)
        }
        for j in range(2)
    ]
    roots = []
    for r, roles in enumerate(ROLES):
        start = 995100000 + 1000 * r
        old, lib, _ = train(lab, spis[roles[0]], start, True)
        assert old["module"]
        archive = [
            pair(lab, spis[t], start + 100 + 18 * h + 6 * i + j, a)
            for h in range(2)
            for i, t in enumerate(MATERIALS)
            for j, a in enumerate(lab.actions)
        ]
        refs = {}
        for j, a in enumerate(lab.actions):
            assert lab.reset(start + 200 + j) == STATE
            refs[a] = asdict(lab.craft(a))
        rows = []
        for gaps in HISTORIES:
            ids = partition(archive, roles, gaps, r)
            assert len(set(ids)) == len(ids) == 18
            options, pending = opportunities(refs, [archive[i] for i in ids], lib, spis)
            rows.append(
                dict(
                    ids=ids,
                    options=options,
                    pending=pending,
                    choices=[rank(options, p) for p in panels],
                )
            )
        roots.append(dict(roles=roles, old=old, archive=archive, refs=refs, rows=rows))
        print("choice", r, lab.steps, flush=True)
    return dict(
        anchor=asdict(anchor),
        spis={k: asdict(s) for k, s in spis.items()},
        panels=panels,
        roots=roots,
    )


def execution_stage(lab, source):
    spis = catalog(KnowledgeEvidence(**source["anchor"]), lab.actions[0])
    assert digest({k: asdict(v) for k, v in spis.items()}) == digest(source["spis"])
    results = []
    for r, root in enumerate(source["roots"]):
        branches = {}
        for i, t in enumerate(MATERIALS):
            start = 995200000 + 1000 * r + 100 * i
            if t == root["roles"][0]:
                run = root["old"]
                p = Position(run["start"])
                p.order = run["order"]
            else:
                run, _, p = train(lab, spis[t], start)
            probes = {}
            if run["module"]:
                mod = run["module"]
                assert (
                    mod["policy_ref"] == digest(p.order)
                    and mod["spi_id"] == spis[t].spi_id
                )
                probes = {
                    a: pair(lab, spis[t], start + 60 + j, a, p)
                    for j, a in enumerate(lab.actions)
                }
            branches[t] = dict(
                learning=None if t == root["roles"][0] else run, probes=probes
            )
        results.append(branches)
        print("execution", r, lab.steps, flush=True)
    return results


def main(out, previous=None, binding=None):
    if previous is not None:
        raw = previous.read_bytes()
        if sha256(raw).hexdigest() != binding:
            raise ValueError("choice digest mismatch")
        source = json.loads(raw)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tic = time.monotonic()
    out.mkdir()
    lab = MovementLab(
        create(out, WORLD), install, step, engine.Textures(constants.root / "assets")
    )
    data = choose_stage(lab) if previous is None else execution_stage(lab, source)
    dump(out / "records.json", data)
    dump(
        out / "runtime.json",
        dict(
            steps=lab.steps,
            seconds=time.monotonic() - tic,
            world=WORLD,
            source=binding,
            device="cpu",
            python=sys.version,
            numpy=np.__version__,
            torch=torch.__version__,
            actions=lab.actions,
        ),
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (2, 4):
        raise RuntimeError("enable assertions and supply output [choices sha256]")
    main(
        Path(sys.argv[1]),
        *([] if len(sys.argv) == 2 else [Path(sys.argv[2]), sys.argv[3]]),
    )
