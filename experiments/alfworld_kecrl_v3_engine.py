"""Versioned 12-slot development scheduler with CPU workers and one learner."""

import argparse
from base64 import b64decode, b64encode
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
from time import perf_counter

from experiments.alfworld_kecrl_v1_gates import QualificationCase, QualificationGate, QualificationRegistry
from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint, durable_write
from experiments.alfworld_kecrl_v3_workers import cpu_worker, eligible_games, kitchen_recipes, split_for, work
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, PublicObservation, Truth
from src.environments.alfworld_kecrl_adapter_v3 import encoded, episode_factory


PARENT = Path("configs/alfworld_kecrl_v1_formal_freeze.json")
CAPS = dict(probe=0, training=250, qualification=240, reuse=30)
LIMIT = 12 * sum(CAPS.values())
FAMILIES = ("NavigateTo", "ManipulateContainer", "TransformObject", "TransferObject")
HEAT = "pick_heat_then_place_in_recep"


def pool(workers):
    if not 1 <= workers <= min(os.cpu_count(), len(os.sched_getaffinity(0)), 32):
        raise ValueError("use 1–32 allowed CPU workers")
    return ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=cpu_worker)


def submit(executor, protocol, ledger, jobs, *, cache="disk"):
    ledger.require(sum(limit for _, _, limit, _ in jobs), "training")
    futures = [executor.submit(work, protocol, game, job, limit, cache, repetitions)
               for game, job, limit, repetitions in jobs]
    return [future.result() for future in futures]


def merge(ledger, result):
    offset = len(ledger.events)
    steps = 0
    for raw in result["events"]:
        event = dict(raw)
        if event["event"] == "reset":
            if (event["role"], event["kind"]) != ("development", "training"):
                raise PermissionError("worker role violation")
            ledger.reset("development", game=event["game"], kind="training", key=event["key"])
        elif event["event"] == "step":
            ledger.charge("training", offset + event.pop("episode"))
            ledger.events[-1].update(event)
            steps += 1
        else:
            raise PermissionError("unexpected worker journal event")
    if steps != result["ledger"]["total"]:
        raise PermissionError("worker ledger mismatch")


def _rows(results):
    from experiments.alfworld_kecrl_skills_v1 import Decision, action_space

    rows = defaultdict(list)
    for result in results:
        for recipe, obs in result["samples"]:
            actions = action_space(obs, recipe.family, recipe.target)
            if recipe.command in actions:
                rows[recipe.family].append(Decision(obs, recipe.target, recipe.family, actions,
                                                   actions.index(recipe.command), 1., True))
    return rows


def _case(game, recipe):
    return QualificationCase(game, recipe.prefix, recipe.start, recipe.hold, recipe.target, recipe.bindings, recipe.scope)


def _discover_qualification(protocol, opening, ledger, spi_id, family):
    cases, attempts = [], defaultdict(int)
    games = eligible_games(protocol, "qualification")
    for floor, game in games:
        if attempts[floor] >= 3 or not Path(game).parts[1].startswith(HEAT + "-"):
            continue
        attempts[floor] += 1
        if ledger.remaining("qualification") < 29:
            break
        adapter = opening(game, "qualification", "qualification")
        try:
            recipes = kitchen_recipes(adapter.reset, adapter.step, spi_id)
        finally:
            adapter.close()
        if family in recipes:
            cases.append((_case(game, recipes[family]), recipes[family]))
            attempts[floor] = 3
        if len(cases) == 3:
            break
    return cases


def _contract(spi_id, recipe, spt_version):
    from src.skills.contracts import ImplementationContract, TransitionRequest
    from src.skills.models import SPI

    aliases = {value: name for name, value in recipe.bindings}

    def symbolic(atom, truth):
        return dict(name=atom.name, args=[aliases[arg] for arg in atom.args], value=truth.value)

    start = tuple(symbolic(atom, truth) for atom, truth in recipe.start)
    hold = tuple(symbolic(atom, truth) for atom, truth in recipe.hold)
    target = symbolic(recipe.target, Truth.TRUE)
    scope = dict(recipe.scope)
    contract = ImplementationContract(start, hold, (target,), {}, {}, {}, scope)
    return SPI(spi_id, recipe.family, recipe.family, str(spt_version), dict(recipe.bindings),
               TransitionRequest(start, target, {}, scope, {}), contract, {}, {}, {})


def _qualify(protocol, opening, ledger, directory, position, model, recipe, version):
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy
    from experiments.alfworld_kecrl_v1_engine import persist_module
    from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig, SPT

    spi = _contract(f"phase3:{position}:{recipe.family}", recipe, version)
    data = model.frozen()
    digest = sha256(data).hexdigest()
    ledger.events.append(dict(event="candidate", spi=spi.spi_id, key=spi.spi_id, sha256=digest, family=recipe.family))
    cases = _discover_qualification(protocol, opening, ledger, spi.spi_id, recipe.family)
    if len(cases) != 3:
        return None
    selection = {item.target: item for _, item in cases}
    library = InMemoryQualifiedSkillLibrary(SPT(recipe.family, recipe.family, str(version), {}),
                                             QualificationConfig(min_samples=3, success_threshold=2 / 3))
    gate = QualificationGate(split_for(protocol), opening, [case for case, _ in cases], library,
                             ledger=ledger, registry=QualificationRegistry())
    iterator = iter(item for _, item in cases)

    def controller(data):
        qualified_case = next(iterator)
        target = selection[qualified_case.target].target
        policy = CommandPolicy.from_frozen(data, next(model.parameters()).device).eval().requires_grad_(False)

        def act(obs):
            actions, index = policy.act(obs, target, recipe.family)
            return actions[index]

        return act

    module = gate.qualify(spi, data, controller)
    if not module:
        return None
    artifact = persist_module(directory / "modules", gate._registry.module_weights(module.module_id), digest)
    entry = dict(module=f"{recipe.family}:{module.module_id}", sha256=digest, artifact=artifact, family=recipe.family,
                 contract=json.loads(encoded(asdict(module.implementation_contract))))
    ledger.events.append(dict(event="module", spi=spi.spi_id, **entry))
    return entry


def _reuse(opening, ledger, game, recipe, entry, device, task):
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy

    if entry["contract"] != json.loads(encoded(asdict(_contract("reuse", recipe, 0).implementation_contract))):
        raise PermissionError("frozen Module scope or guard differs")
    data = Path(entry["artifact"]).read_bytes()
    if sha256(data).hexdigest() != entry["sha256"]:
        raise PermissionError("Module changed")
    policy = CommandPolicy.from_frozen(data, device).eval().requires_grad_(False)
    adapter = opening(game, "development", "reuse")
    reached, outcome = False, "unknown"
    try:
        obs = adapter.reset(f"reuse:{task}:{recipe.family}")
        for command in recipe.prefix:
            result = adapter.step(command)
            obs = result.observation
            if result.terminated or result.truncated:
                outcome = "success" if result.reward == 1 else "failure"
                break
        else:
            if obs.permits((*recipe.start, *recipe.hold)):
                actions, index = policy.act(obs, recipe.target, recipe.family)
                result = adapter.step(actions[index])
                reached = result.observation.detect(recipe.target) is Truth.TRUE and result.observation.permits(recipe.hold)
                outcome = "success" if result.reward == 1 else "unknown"
        ledger.events.append(dict(event="score", episode=adapter._episode, outcome=outcome, task=task,
                                  snapshot="online", module=entry["module"], capability=reached))
    finally:
        adapter.close()


def _dump_row(row):
    return dict(text=row.observation.text, turn=row.observation.turn,
                facts=[[atom.name, atom.args, value.value] for atom, value in row.observation.facts],
                goal=[row.goal.name, row.goal.args], family=row.family, actions=row.actions, chosen=row.chosen,
                reward=row.reward, proposal=row.proposal)


def _restore_row(row):
    from experiments.alfworld_kecrl_skills_v1 import Decision

    facts = tuple((Atom(name, tuple(args)), Truth(value)) for name, args, value in row["facts"])
    name, args = row["goal"]
    return Decision(PublicObservation(row["text"], row["turn"], facts), Atom(name, tuple(args)), row["family"],
                    tuple(row["actions"]), row["chosen"], row["reward"], row["proposal"])


def checkpoint_state(skills, ledger, modules, slots, seconds):
    import torch

    return dict(slots=slots, seconds=seconds, ledger=ledger.snapshot(), events=ledger.events, modules=modules,
                priors={family: b64encode(model.frozen()).decode() for family, model in skills.priors.items()},
                history={family: [[pos, [_dump_row(row) for row in rows]] for pos, rows in history.items()]
                         for family, history in skills.history.items()},
                versions=skills.versions, optimizer_steps=skills.optimizer_steps, rng=torch.get_rng_state().tolist(),
                cuda_rng=torch.cuda.get_rng_state(skills.device).tolist() if skills.device.type == "cuda" else None)


def restore_state(state, skills, ledger):
    import torch
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy

    ledger._steps, ledger._resets, ledger.events = state["ledger"]["steps"], state["ledger"]["resets"], state["events"]
    skills.priors = {family: CommandPolicy.from_frozen(b64decode(data), skills.device)
                     for family, data in state["priors"].items()}
    skills.history = {family: {pos: tuple(_restore_row(row) for row in rows) for pos, rows in history}
                      for family, history in state["history"].items()}
    skills.versions, skills.optimizer_steps = state["versions"], state["optimizer_steps"]
    torch.set_rng_state(torch.tensor(state["rng"], dtype=torch.uint8))
    if skills.device.type == "cuda":
        torch.cuda.set_rng_state(torch.tensor(state["cuda_rng"], dtype=torch.uint8), skills.device)


def run(protocol, device, workers, directory, stop_after, order, *, cache="disk"):
    import torch
    from experiments.alfworld_kecrl_skills_v1 import SkillEvolution
    from experiments.alfworld_kecrl_v3_audit import audit

    seed = protocol["seeds"][0]
    torch.manual_seed(seed) if device.type == "cuda" else torch.random.default_generator.manual_seed(seed)
    ledger, skills = InteractionLedger(LIMIT), SkillEvolution(device, evolve=True)
    from experiments.alfworld_kecrl_v3_audit import source_binding
    checkpoint = SlotCheckpoint(directory, dict(order=order, seed=seed, cache=cache, workers=workers,
                                                protocol_sha=sha256(encoded(protocol)).hexdigest(),
                                                dependencies=source_binding(), device=str(device)))
    previous = checkpoint.restore()
    modules, begin, elapsed = {}, 0, 0.
    if previous:
        restore_state(previous, skills, ledger)
        modules, begin, elapsed = previous["modules"], previous["slots"], previous["seconds"]
        audit(dict(ledger=ledger.snapshot(), events=ledger.events, order=order), protocol)

    opening = episode_factory(split_for(protocol), protocol["corpus"]["root"], ledger,
                              roles={"development", "qualification"}, limit=60, cache=cache, seed=seed)
    tasks = {task["id"]: task for task in protocol["tasks"]}
    schedule = protocol["orders"][order]
    practice_pool = [game for _, game in eligible_games(protocol, "development")
                     if Path(game).parts[1].startswith(HEAT + "-")]
    training = {task: [game for _, game in eligible_games(protocol, "development", task=tasks[task])][:2] for task in schedule}
    chosen = {game for games in training.values() for game in games}
    practice_pool = [game for game in practice_pool if game not in chosen]
    with pool(workers) as executor:
        for position in range(begin, min(stop_after, len(schedule))):
            task, started = schedule[position], perf_counter()
            practice = practice_pool[position]
            jobs = [(game, "task", 32, 1) for game in training[task]] + [(practice, "fixture", 160, 3)]
            checkpoint.start(position, CAPS)
            with ledger.position(CAPS):
                ledger.events.append(dict(event="position", position=position, task=task))
                results = submit(executor, protocol, ledger, jobs, cache=cache)
                for result in results:
                    merge(ledger, result)
                rows = _rows(results)
                recipes = {recipe.family: recipe for recipe, _ in results[-1]["samples"]}
                candidate_family = FAMILIES[position % len(FAMILIES)]
                if position < len(FAMILIES) and candidate_family in rows and candidate_family not in modules:
                    candidate = skills.instantiate(candidate_family)
                    for _ in range(32):
                        skills.adapt(candidate, rows[candidate_family])
                    module = _qualify(protocol, opening, ledger, directory, position, candidate,
                                      recipes[candidate_family], skills.versions[candidate_family])
                    if module:
                        modules[candidate_family] = module
                for family, entry in modules.items():
                    if family in recipes and ledger.remaining("reuse") >= len(recipes[family].prefix) + 1:
                        _reuse(opening, ledger, practice, recipes[family], entry, device, task)
                skills.commit_sources(position, rows)
                ledger.events.append(dict(event="snapshot", modules={entry["module"]: entry["sha256"]
                                                                     for entry in modules.values()}))
            elapsed += perf_counter() - started
            checkpoint.seal(checkpoint_state(skills, ledger, modules, position + 1, elapsed))
            print(task, ledger.total, sorted(modules), flush=True)
    result = dict(ledger=ledger.snapshot(), events=ledger.events, order=order, seconds=elapsed, versions=skills.versions,
                  optimizer_steps=skills.optimizer_steps, modules=modules, device=str(device), workers=workers)
    result["audit"] = audit(result, protocol)
    return result


def main():
    import torch
    from experiments.alfworld_kecrl_skills_v1 import compute_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu1"), default="gpu1")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--order", choices=("default", "reverse"), default="default")
    parser.add_argument("--stop-after", type=int, choices=range(1, 13), default=12)
    parser.add_argument("--run-id", required=True)
    opts = parser.parse_args()
    if not opts.run_id or not opts.run_id.replace("-", "").isalnum():
        raise ValueError("restricted run identifier required")
    directory = Path("checkpoints/alfworld-kecrl-v1") / opts.run_id
    destination = Path("results/alfworld-kecrl-v1") / f"{opts.run_id}-through-{opts.stop_after}.json"
    if destination.exists():
        raise FileExistsError(destination)
    protocol = json.loads(PARENT.read_text())["protocol"]
    torch.set_num_threads(1)
    result = run(protocol, compute_device(opts.device), opts.workers, directory, opts.stop_after, opts.order)
    durable_write(destination, encoded(result), exclusive=True)


if __name__ == "__main__":
    main()
