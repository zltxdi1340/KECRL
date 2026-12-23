"""Two-stage, same-world comparison of learning statistics sharing."""

from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
import json, sys, time
import numpy as np
import torch

from src.algorithms.spi_sharing import estimate
from src.environments.mars_schema_v10 import MATERIALS, MovementLab
from src.skills.mars_position_v11 import Position
from src.skills.models import InMemoryQualifiedSkillLibrary
from src.knowledge.contracts import KnowledgeEvidence
from experiments.mars_decision_v11 import (
    catalog,
    digest,
    desired,
    record,
    observe,
    pair,
    TEMPLATE,
    GATE,
    ROLES,
    BUDGET,
    WEIGHT,
    PRICE,
    WORLD,
    create,
    engine,
    constants,
    install,
    step,
    dump,
)

PRIOR = "3a307d475432b489b3bdba122bdfc137ccbbe0aee15dc5f89dcbd40f003ce702"
CANDIDATES = tuple((k, t) for k in (1, 2, 3) for t in MATERIALS)
METHODS = ("independent", "pooled", "adaptive", "binary")


def load_checked(path, sha):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != sha:
        raise ValueError("input digest mismatch")
    return json.loads(raw)


def bind(spi, k):
    scope = tuple(range(k))
    constraints = {"allowed_permutations": scope}
    binding = dict(spi.parameter_binding, **constraints)
    contract = replace(
        spi.implementation_contract, implementation_constraints=constraints
    )
    req = spi.transition_request
    req = replace(req, execution_context=dict(req.execution_context, **constraints))
    identity = digest(
        dict(source=spi.spi_id, contract=asdict(contract), binding=binding, dose=4)
    )
    return replace(
        spi,
        spi_id="spi:" + identity,
        parameter_binding=binding,
        transition_request=req,
        implementation_contract=contract,
        adaptation_spec=dict(spi.adaptation_spec, practice=4, checks=12),
    )


def specs(previous, actions):
    initial = catalog(KnowledgeEvidence(**previous["anchor"]), actions[0])
    assert digest({k: asdict(s) for k, s in initial.items()}) == digest(
        previous["spis"]
    )
    return {(k, t): bind(initial[t], k) for k, t in CANDIDATES}


def start_seed(future, r, slot, repeat):
    return (997200000 if future else 996000000) + 24000 * r + 480 * (4 * slot + repeat)


def schedule(base, k, offset, j):
    return base + 12 * (offset + j) + 4 * (j % k) + (j // k) % 4


def train(lab, spi, base):
    k = len(spi.parameter_binding["allowed_permutations"])
    target = spi.parameter_binding["goal"]["object"]
    policy = Position(base)
    desired_state = desired(spi)
    run = dict(start=base, spi=spi.spi_id)
    for stage, offset, n in (("pre", 0, 12), ("practice", 12, 4), ("checks", 16, 12)):
        if stage == "checks":
            frozen = digest(policy.order)
        rows = []
        for j in range(n):
            seed = schedule(base, k, offset, j)
            row = observe(lab, policy, target, desired_state, seed)
            rows.append(row)
            if stage == "practice":
                policy.update(row["context"], row["hit"])
        run[stage] = rows
    assert digest(policy.order) == frozen
    hits = sum(row["hit"] for row in run["checks"])
    lib = InMemoryQualifiedSkillLibrary(TEMPLATE, GATE)
    mod = lib.qualify(spi, frozen, hits, hits, 12)
    run.update(module=asdict(mod) if mod else None, order=policy.order)
    return run, policy


def decide(menu, old, ids, forecasts):
    bids = {}
    for t, entry in menu.items():
        n = len(entry["questions"])
        reused = t == old
        assert reused == (entry["module"] is not None)
        key = entry["spi"] if reused else ids[t]
        q, d = (1.0, 0.0) if reused else (forecasts[key]["q"], forecasts[key]["delta"])
        fixed = 0 if reused else 16
        cap = fixed + 3 * n
        expected = fixed + 3 * n * q
        score = (
            q * sum(b for _, b in entry["questions"]) + WEIGHT * d - PRICE * expected
        )
        bids[t] = dict(key=key, value=score, cost=expected, cap=cap)
    winner = min(
        (t for t, b in bids.items() if b["cap"] <= BUDGET and b["value"] > 0),
        key=lambda t: (-bids[t]["value"], bids[t]["cost"], bids[t]["key"]),
        default=None,
    )
    return dict(selected=winner, bids=bids)


def forecast_root(lab, r, root, skills):
    history = {}
    for slot, key in enumerate(CANDIDATES):
        spi = skills[key]
        history[spi.spi_id] = [
            train(lab, spi, start_seed(False, r, slot, j))[0] for j in range(4)
        ]
    samples = {k: [record(run) for run in trials] for k, trials in history.items()}
    forecasts, links = estimate(samples)
    forecasts["binary"] = estimate(samples, binary=True)[0]["adaptive"]
    serial = {
        m: {k: asdict(v) for k, v in values.items()} for m, values in forecasts.items()
    }
    choices = []
    for k in range(1, 4):
        ids = {t: skills[k, t].spi_id for t in MATERIALS}
        choices.append(
            [
                {
                    m: decide(row["options"], root["roles"][0], ids, serial[m])
                    for m in METHODS
                }
                for row in root["rows"]
            ]
        )
    return dict(history=history, predictions=serial, links=links, choices=choices)


def probe(lab, k, spi, base, policy, module):
    assert module["policy_ref"] == digest(policy.order)
    assert module["spi_id"] == spi.spi_id and digest(
        module["implementation_contract"]
    ) == digest(asdict(spi.implementation_contract))
    assert module["experience_summary"] == {"samples": 12, "successes": 12}
    out = {}
    for j, a in enumerate(lab.actions):
        seed = schedule(base, k, 28, j)
        if seed // 4 % 3 not in spi.parameter_binding.get(
            "allowed_permutations", range(3)
        ):
            raise ValueError("deployment outside qualified range")
        out[a] = pair(lab, spi, seed, a, policy)
    return out


def future_root(lab, r, root, skills, all_range):
    outcomes = {}
    for slot, (k, t) in enumerate(CANDIDATES):
        spi = skills[k, t]
        samples = []
        for rep in range(4):
            base = start_seed(True, r, slot, rep)
            run, p = train(lab, spi, base)
            run["probes"] = (
                probe(lab, k, spi, base, p, run["module"]) if run["module"] else {}
            )
            samples.append(run)
        outcomes[spi.spi_id] = samples
    old = root["roles"][0]
    policy = Position(root["old"]["start"])
    policy.order = root["old"]["order"]
    prior = [
        probe(
            lab,
            k,
            all_range[old],
            start_seed(True, r, 9, k - 1),
            policy,
            root["old"]["module"],
        )
        for k in range(1, 4)
    ]
    return dict(samples=outcomes, old=prior)


def main(out, previous, lock=None, sha=None):
    prev = load_checked(previous, PRIOR)
    future = lock is not None
    if future:
        bound = load_checked(lock, sha)
        assert len(bound["roots"]) == 12 and bound["previous"] == PRIOR
    tic = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir()
    lab = MovementLab(
        create(out, WORLD), install, step, engine.Textures(constants.root / "assets")
    )
    skills = specs(prev, lab.actions)
    bindings = [dict(k=k, t=t, spi=asdict(skills[k, t])) for k, t in CANDIDATES]
    if future:
        assert digest(bindings) == digest(bound["bindings"])
    all_range = catalog(KnowledgeEvidence(**prev["anchor"]), lab.actions[0])
    assert len(prev["roots"]) == len(ROLES)
    roots = []
    for r, root in enumerate(prev["roots"]):
        assert tuple(root["roles"]) == ROLES[r] and len(root["rows"]) == 8
        roots.append(
            future_root(lab, r, root, skills, all_range)
            if future
            else forecast_root(lab, r, root, skills)
        )
        print(r, lab.steps, flush=True)
    dump(
        out / "records.json",
        dict(previous=PRIOR, bound=sha, bindings=bindings, roots=roots),
    )
    dump(
        out / "runtime.json",
        dict(
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
            world=WORLD,
            actions=lab.actions,
            seconds=time.monotonic() - tic,
            steps=lab.steps,
        ),
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (3, 5):
        raise RuntimeError("enable assertions; out previous [lock sha]")
    main(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        *([Path(sys.argv[3]), sys.argv[4]] if len(sys.argv) == 5 else []),
    )
