"""Prepare only role-bound train-tree recipes, from native public feedback."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path

from experiments.alfworld_kecrl_planner_v1 import OPENABLE, TaskGoal, category, named_locations
from experiments.alfworld_kecrl_v1_evaluator import digest, verify_freeze
from experiments.alfworld_kecrl_v1_gates import OpenProbePlan, _probe_pair
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_engine import _case, _contract
from experiments.alfworld_kecrl_v3_production import game_path, recipe_from
from experiments.alfworld_kecrl_v3_workers import cpu_worker, eligible_games, split_for
from experiments.alfworld_kecrl_v36_custody import FREEZE as PARENT
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, Truth
from src.environments.alfworld_kecrl_adapter_v3 import encoded
from src.environments.alfworld_kecrl_adapter_v37 import clean_episode_factory


ROSTER = Path("results/alfworld-kecrl-v1/v36-stage1-custodian-path-roster.json")
ROSTER_SHA = "b24233b2fb4826f0ee8f9711fea8c3489a4c70400d787a22fd62babc9eebd01c"
PARENT_SHA = "2d372ec027b8c48a72461d2485c50dc6ccfc096257ceb582a65b79f49284c4b2"
PREPARED = Path("results/alfworld-kecrl-v1/v37-stage1-prepared-inputs.json")
SURFACES = {"countertop", "sidetable"}
TRANSFORMS = {
    "Heated": ("heat", ("microwave",)),
    "Cooled": ("cool", ("fridge",)),
    "Cleaned": ("clean", ("sinkbasin", "sink")),
}


def roster():
    raw = ROSTER.read_bytes()
    if sha256(raw).hexdigest() != ROSTER_SHA or ROSTER.stat().st_mode & 0o222:
        raise PermissionError("custodian roster changed or is writable")
    result = json.loads(raw)
    if result["freeze_sha256"] != PARENT_SHA:
        raise PermissionError("custodian roster bound to another parent")
    return result["seeds"]


def rank(seed, game):
    return sha256(f"{seed}:{game}".encode()).digest(), game


def object_locations(adapter, key):
    obs = adapter.reset(key)
    goal = TaskGoal.parse(obs.text)
    locations = named_locations(obs)
    sources = {}
    for name in locations:
        result = adapter.step(f"go to {name}")
        if result.terminated or result.truncated:
            break
        obs = result.observation
        opened = Atom("Open", (name,))
        commands = [f"go to {name}"]
        if category(name) in OPENABLE and obs.detect(opened) is Truth.FALSE:
            result = adapter.step(f"open {name}")
            if result.terminated or result.truncated:
                break
            obs = result.observation
            commands.append(f"open {name}")
        for atom, value in obs.facts:
            if (atom.name == "In" and atom.args[1] == name and value is Truth.TRUE
                    and obs.detect(Atom("At", (name,))) is Truth.TRUE):
                sources.setdefault((atom.args[0], name), tuple(commands))
    return goal, locations, sources


def recipe(prefix, start, hold, target, command, bindings, scope):
    def rows(atoms):
        return [[atom.name, list(atom.args), True] for atom in atoms]
    return dict(prefix=list(prefix), start=rows(start), hold=rows(hold), target=[target.name, list(target.args)],
                command=command, bindings=bindings, scope=scope)


def qualify_candidate(opening, game, family, spec):
    case = recipe_from(spec, family)
    adapter = opening(game, "qualification", "qualification")
    try:
        obs = adapter.reset("recipe-validation")
        for action in case.prefix:
            result = adapter.step(action)
            obs = result.observation
            if result.terminated or result.truncated:
                return False
        if not obs.permits((*case.start, *case.hold, (case.target, Truth.FALSE))):
            return False
        result = adapter.step(case.command)
        return not result.truncated and result.observation.permits((*case.hold, (case.target, Truth.TRUE)))
    finally:
        adapter.close()


def qualifications(opening, game, locations, sources, goal):
    choices = {}

    def add(family, name, spec):
        key = family, spec["target"][0], name
        choices.setdefault(key, spec)

    for location in locations:
        scope = {"receptacle_class": category(location)}
        nearby = Atom("At", (location,))
        add("NavigateTo", category(location), recipe((), (), (), nearby, f"go to {location}", {"$r": location}, scope))
        if category(location) in OPENABLE:
            add("ManipulateContainer", category(location), recipe((f"go to {location}",), (nearby,), (nearby,),
                Atom("Open", (location,)), f"open {location}", {"$r": location}, scope))
    pairs = sorted(sources, key=lambda pair: (category(pair[0]) != goal.object_class, pair))
    for obj, source in pairs:
        holding = Atom("Holding", (obj,))
        nearby, inside = Atom("At", (source,)), Atom("In", (obj, source))
        held = (nearby, Atom("Open", (source,))) if category(source) in OPENABLE else (nearby,)
        add("TransferObject", category(source), recipe((*sources[obj, source], "inventory"), (*held, inside), held,
            holding, f"take {obj} from {source}", {"$r": source, "$o": obj}, {"receptacle_class": category(source)}))
        prefix = (*sources[obj, source], f"take {obj} from {source}")
        if goal.light and category(obj) == goal.destination_class:
            add("ManipulateContainer", category(obj), recipe((*sources[obj, source], f"examine {obj}"), (nearby, inside),
                (nearby,), Atom("Toggled", (obj,)), f"use {obj}", {"$r": source, "$o": obj}, {"appliance_class": category(obj)}))
        if category(obj) == goal.object_class:
            for location in locations:
                if category(location) != goal.destination_class or goal.light:
                    continue
                near = Atom("At", (location,))
                guards = (near, Atom("Open", (location,))) if category(location) in OPENABLE else (near,)
                approach = (*prefix, f"go to {location}")
                if len(guards) == 2:
                    approach += (f"open {location}",)
                add("TransferObject", category(location), recipe(approach, (*guards, holding), guards, Atom("In", (obj, location)),
                    f"move {obj} to {location}", {"$o": obj, "$r": location}, {"receptacle_class": category(location)}))
            if goal.transform in TRANSFORMS:
                verb, kinds = TRANSFORMS[goal.transform]
                for location in locations:
                    if category(location) not in kinds:
                        continue
                    guards = (Atom("Holding", (obj,)), Atom("At", (location,)))
                    add("TransformObject", category(location), recipe((*prefix, f"go to {location}", f"examine {obj}"),
                        guards, guards, Atom(goal.transform, (obj,)), f"{verb} {obj} with {location}",
                        {"$r": location, "$o": obj}, {"appliance_class": category(location)}))
    return choices


def acquisition(opening, ledger, game, goal, locations, sources):
    if goal.transform in ("Heated", "Cooled"):
        verb, kinds = TRANSFORMS[goal.transform]
        # The ablated literal concerns the appliance, with the same object in both
        # interventions. Prefer the native task's class, then a detected scene object.
        expected = sorted(sources, key=lambda pair: (category(pair[0]) != goal.object_class, pair))
        for obj, place in expected:
            for appliance in locations:
                if category(appliance) not in kinds:
                    continue
                prefix = (*sources[obj, place], f"take {obj} from {place}", f"go to {appliance}", f"examine {obj}")
                plan = OpenProbePlan(game, prefix, obj, appliance, verb)
                replay = _probe_pair(opening, ledger, plan, "knowledge_acquisition")
                if replay.counterexample:
                    return dict(prefix=list(prefix), object_id=obj, appliance=appliance, action=verb,
                                rehearsal_sha256=replay.receipt, rehearsal_steps=replay.cost,
                                task_object_class=category(obj) == goal.object_class)
    return None


def surface_recipes(opening, ledger, game, goal, locations, sources):
    from experiments.alfworld_kecrl_v37_surface import CONTROLS, run_pair

    result = {}
    controls = [name for name in locations if category(name) in CONTROLS]
    objects = sorted(sources, key=lambda pair: (category(pair[0]) != goal.object_class, pair))
    for surface in [name for name in locations if category(name) in SURFACES]:
        kind = category(surface)
        if kind in result:
            continue
        for obj, origin in objects[:4]:
            if kind in result:
                break
            for control in controls[:2]:
                row = dict(game=game, prefix=[*sources[obj, origin], f"take {obj} from {origin}"],
                           object_id=obj, surface=surface, control=control, action="move")
                receipt = run_pair(opening, ledger, row)
                if receipt["witness"]:
                    result[kind] = {**row, "rehearsal_sha256": receipt["digest"], "rehearsal_steps": receipt["cost"]}
                    break
    return result


def inspect(protocol, row, role):
    game_path(protocol, row["game"], role, row["sha256"])
    ledger = InteractionLedger(1200)
    opening = clean_episode_factory(split_for(protocol), protocol["corpus"]["root"], ledger, roles={role}, limit=120)
    channel = "qualification" if role == "qualification" else "probe"
    adapter = opening(row["game"], role, channel)
    try:
        goal, locations, sources = object_locations(adapter, "public-discovery")
    finally:
        adapter.close()
    if role == "qualification":
        choices = qualifications(opening, row["game"], locations, sources, goal)
        checked = {}
        for key, spec in choices.items():
            if qualify_candidate(opening, row["game"], key[0], spec):
                checked[key] = spec
        return checked
    return dict(thermal=acquisition(opening, ledger, row["game"], goal, locations, sources),
                surface=surface_recipes(opening, ledger, row["game"], goal, locations, sources))


def jobs(data):
    result = {}
    for slots in data.values():
        for slot in slots.values():
            for label, role in (("qualification_paths", "qualification"),
                                ("acquisition_candidate_paths", "knowledge_acquisition")):
                for row in slot[label]:
                    result[(row["game"], role)] = row
    return result


def prepare(protocol, data, workers):
    queue = jobs(data)
    discovered = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"), initializer=cpu_worker) as pool:
        futures = {pool.submit(inspect, protocol, row, key[1]): key for key, row in queue.items()}
        for future in as_completed(futures):
            discovered[futures[future]] = future.result()
            if len(discovered) % 50 == 0 or len(discovered) == len(queue):
                print(f"native scenes inspected: {len(discovered)}/{len(queue)}", flush=True)
    surfaces = {}
    for seed, slots in data.items():
        pool = {row["game"]: row for slot in slots.values() for row in slot["acquisition_candidate_paths"]}
        per_scope = {kind: {} for kind in SURFACES}
        for game, binding in sorted(pool.items(), key=lambda item: rank(seed, item[0])):
            for kind, row in discovered[game, "knowledge_acquisition"]["surface"].items():
                per_scope[kind].setdefault(binding["floorplan"], {**binding, **row})
        surfaces[seed] = {"P0": list(per_scope["countertop"].values()), "P1": list(per_scope["sidetable"].values())}
    return assemble(protocol, data, discovered, surfaces)


def assemble(protocol, data, discovered, surfaces):
    development = [game for _, game in eligible_games(protocol, "development")]
    tasks = {row["id"]: row for row in protocol["tasks"]}
    root = Path(protocol["corpus"]["root"])
    by_seed, counts = {}, Counter()
    missing = []
    for seed, slots in data.items():
        outputs = {}
        for task, roster_slot in slots.items():
            spec = tasks[task]
            qualification = roster_slot["qualification_paths"]
            candidates = [discovered[row["game"], "qualification"] for row in qualification]
            common = set.intersection(*(set(group) for group in candidates))
            if not common:
                missing.append(("qualification", seed, task))
                continue
            groups = {}
            for family in sorted({key[0] for key in common}):
                options = sorted(key for key in common if key[0] == family)
                preference = {"TransferObject": "Holding" if spec["shard"] == 0 else "In",
                              "ManipulateContainer": "Toggled" if spec["family"] == "look_at_obj_in_light" else "Open"}.get(family)
                key = min(options, key=lambda value: (value[1] != preference, value))
                group = [dict(game=row["game"], sha256=row["sha256"], recipe=source[key])
                         for row, source in zip(qualification, candidates, strict=True)]
                recipes = [recipe_from(row["recipe"], family) for row in group]
                contract = _contract("recipe-audit", recipes[0], 0).implementation_contract
                if not all(_case(row["game"], bound).matches(contract) for row, bound in zip(group, recipes, strict=True)):
                    raise PermissionError("three public recipes must share one exact contract")
                groups[family] = group
            counts["qualification_paths"] += len(qualification)
            counts["qualification_replays"] += sum(map(len, groups.values()))
            probes = []
            for row in roster_slot["acquisition_candidate_paths"]:
                rehearsal = discovered[row["game"], "knowledge_acquisition"]["thermal"]
                if rehearsal is None:
                    missing.append(("probe", seed, task, row["floorplan"]))
                    continue
                counts["heat_cool_paths"] += 1
                probes.append({**row, **rehearsal})
            pool = [game for game in development if Path(game).parts[1].rsplit("-", 4)[0] == spec["family"]
                    and sha256(game.encode()).digest()[0] % 2 == spec["shard"]]
            chosen = sorted(pool, key=lambda game: rank(seed, game))[:8]
            if len(chosen) < 8:
                raise PermissionError("insufficient paired development scenes")
            rows = [dict(game=game, sha256=digest(root / game)) for game in chosen]
            outputs[task] = dict(training=rows[:6], reuse=rows[6:], qualification=groups, probe=probes,
                                 surface_probe=surfaces[seed].get(task, []))
            counts["fixed_surface_witnesses"] += len(outputs[task]["surface_probe"])
        by_seed[seed] = outputs
    if missing or (counts["qualification_paths"], counts["heat_cool_paths"]) != (180, 260):
        raise RuntimeError(f"incomplete public preparation; counts={dict(counts)}, gaps={missing}")
    if any(not rows[task] for rows in surfaces.values() for task in ("P0", "P1")):
        raise RuntimeError(f"fixed scope lacks independent witness floors: {[(seed, [len(rows[slot]) for slot in ('P0', 'P1')]) for seed, rows in surfaces.items()]}")
    return dict(schema="alfworld-v37-prepared-stage1-inputs", status="prepared_not_authorized",
                roster_sha256=ROSTER_SHA, parent_freeze_sha256=PARENT_SHA, counts=dict(counts),
                seeds=by_seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16, choices=range(1, 33))
    args = parser.parse_args()
    if PREPARED.exists():
        raise FileExistsError(PREPARED)
    parent = verify_freeze(PARENT, PARENT_SHA)
    result = prepare(parent["protocol"], roster(), args.workers)
    durable_write(PREPARED, encoded(result), exclusive=True)
    PREPARED.chmod(0o444)
    print(json.dumps(result["counts"], sort_keys=True), digest(PREPARED))
