"""Isolated Mars proof of shared predicate, intervention and skill interfaces."""

from dataclasses import asdict
import sys, time
from pathlib import Path

import torch
import numpy as np
from src.environments.mars_schema_v10 import MovementLab, goal, SCOPE, MATERIALS
from src.knowledge.contracts import InMemoryKnowledgeBank
from src.knowledge.intervention_goals import Questions
from src.skills.models import QualificationConfig, InMemoryQualifiedSkillLibrary
from src.skills.intervention_spi import family
from src.planning.intervention import plan
from experiments.mars_evolve_v5 import (
    WORLD,
    create,
    engine,
    constants,
    step,
    install,
    dump,
)


def prepare(lab, bank, template):
    initial = lab.reset(994000000)
    action = lab.actions[0]
    control = lab.craft(action)
    graph = Questions(bank, control, target=goal(action), scope=SCOPE)
    config = QualificationConfig(
        min_samples=8, success_threshold=1.0, contract_threshold=1.0
    )
    library = InMemoryQualifiedSkillLibrary(template, config)
    registered = []
    trials = []
    for i, d in enumerate(graph.demands()):
        proposal = plan(d, initial, bank, [], [template])
        if not proposal.proposals:
            continue
        (spi,) = proposal.proposals
        records = []
        for r in range(8):
            seed = 994000100 + 100 * i + r
            state = lab.reset(seed)
            assert state == initial
            success = lab.position(spi.implementation_contract)
            observed = lab.read()
            assert success == (observed == d.desired)
            records.append(
                dict(
                    seed=seed,
                    success=success,
                    log=lab.log,
                    observed={p.key: y for p, y in observed.items()},
                )
            )
        passes = sum(x["success"] for x in records)
        module = library.qualify(
            spi, "scripted_one_step_position_v10", passes, passes, len(records)
        )
        if module:
            registered.append(module)
        trials.append(
            dict(
                target=d.change.spec(),
                spi=asdict(spi),
                checks=records,
                module=asdict(module) if module else None,
            )
        )
    partial = InMemoryQualifiedSkillLibrary(template, config, registered[:1])
    return dict(control=asdict(control), qualification=trials), {
        "cold": [],
        "partial": [partial],
        "full": [library],
    }


def options(q, state, bank, templates, libraries):
    result = {}
    for d in q.demands():
        p = plan(d, state, bank, libraries, templates)
        result[d.change.key] = (d, p)
    return result


def describe(opts):
    return {
        k: dict(
            bits=d.bits,
            status=p.status,
            reason=p.reason,
            proposals=[x.spi_id for x in p.proposals],
            modules=[s.module_id for s in p.steps if s.module_id],
        )
        for k, (d, p) in opts.items()
    }


def case(lab, bank, template, libs, seed, action, catalog):
    state = lab.reset(seed)
    control = lab.craft(action)
    q = Questions(bank, control, target=goal(action), scope=SCOPE)
    baseline = {}
    for tag, libraries in libs.items():
        decisions = options(q, state, bank, [template], libraries)
        baseline[tag] = describe(decisions)
        for d, p in decisions.values():
            for spi in p.proposals:
                catalog.setdefault(spi.spi_id, asdict(spi))
    remaining = 9
    path = []
    while remaining >= 3:
        opts = options(q, state, bank, [template], libs["full"])
        ready = [
            (d, p)
            for d, p in opts.values()
            if p.status == "reuse" and len(p.steps) == 1
        ]
        if not ready:
            break
        d, p = min(ready, key=lambda item: (-item[0].bits / 3, item[0].change.key))
        req = p.steps[0]
        mod = libs["full"][0].modules[req.module_id]
        assert mod.policy_ref == "scripted_one_step_position_v10"
        assert state == lab.reset(seed)
        a = lab.craft(action)
        assert a == control
        log_a = lab.log
        assert state == lab.reset(seed)
        ok = lab.position(mod.implementation_contract)
        remaining -= len(log_a) + len(lab.log)
        row = dict(
            menu=describe(opts),
            selected=d.change.key,
            request=asdict(req.request),
            module=mod.module_id,
            control=asdict(a),
            control_steps=log_a,
            trial_steps=lab.log,
        )
        if not ok or lab.read() != d.desired:
            row["outcome"] = "position_failed"
            path.append(row)
            break
        trial = lab.craft(action, d.change)
        remaining -= 1
        assert remaining >= 0
        assert q.update(d, a, trial)
        row.update(outcome="local_update", trial=asdict(trial), remaining=remaining)
        path.append(row)
    pending = describe(options(q, state, bank, [template], libs["full"]))
    return dict(
        seed=seed,
        action=action,
        control=asdict(control),
        initial=baseline,
        path=path,
        pending=pending,
        stop="budget" if remaining < 3 else "no_ready_path",
    )


def main(out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir()
    lab = MovementLab(
        create(out, WORLD), install, step, engine.Textures(constants.root / "assets")
    )
    bank = InMemoryKnowledgeBank()
    template = family(
        "position",
        SCOPE,
        "nearby",
        [False],
        MATERIALS,
        direct=True,
        program="scripted_one_step_position_v10",
        cap=1,
    )
    setup, libs = prepare(lab, bank, template)
    dump(out / "qualification.json", setup)
    if not libs["full"][0].modules:
        raise RuntimeError("no qualified implementation")
    catalog = {}
    for j in range(8):
        rows = [
            case(lab, bank, template, libs, 994100000 + 100 * j + i, action, catalog)
            for i, action in enumerate(lab.actions)
        ]
        dump(out / f"cases-{j}.json", rows)
        print(j, len(rows), lab.steps, flush=True)
    dump(out / "candidates.json", catalog)
    dump(
        out / "runtime.json",
        dict(
            steps=lab.steps,
            seconds=time.monotonic() - start,
            device="cpu",
            python=sys.version,
            numpy=np.__version__,
            torch=torch.__version__,
            world=WORLD,
            actions=lab.actions,
            template=asdict(template),
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(Path(sys.argv[1]))
