"""CPU workers receive only authorized paths and collect public trajectories."""

from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner, OPENABLE, TaskGoal, category, named_locations
from experiments.alfworld_kecrl_v1_gates import SceneSplit
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, Truth
from src.environments.alfworld_kecrl_adapter_v3 import CACHE_STATS, episode_factory


def cpu_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def split_for(protocol):
    return SceneSplit(protocol["corpus"]["floorplans"], {task["family"] for task in protocol["tasks"]})


def eligible_games(protocol, role, *, task=None):
    if role not in {"development", "qualification", "knowledge_acquisition"}:
        raise PermissionError("sealed scene enumeration not available to the runner")
    corpus = protocol["corpus"]
    root = Path(corpus["root"])
    floors = set(corpus["floorplans"][role])
    allowed = split_for(protocol)
    for path in sorted((root / "train").glob("*/*/game.tw-pddl")):
        game = path.relative_to(root).as_posix()
        family, _, _, _, floor = path.parents[1].name.rsplit("-", 4)
        if int(floor) not in floors or game in corpus["excluded_smoke_games"]:
            continue
        if task and (family != task["family"] or sha256(game.encode()).digest()[0] % 2 != task["shard"]):
            continue
        try:
            allowed.validate(game, role)
        except PermissionError:
            continue
        yield int(floor), game


@dataclass(frozen=True)
class Recipe:
    family: str
    prefix: tuple[str, ...]
    start: tuple[tuple[Atom, Truth], ...]
    hold: tuple[tuple[Atom, Truth], ...]
    target: Atom
    command: str
    bindings: tuple[tuple[str, str], ...]
    scope: tuple[tuple[str, str], ...]


def requirements(*atoms):
    return tuple((atom, Truth.TRUE) for atom in atoms)


def kitchen_recipes(reset, step, key):
    obs = reset(key)
    recipes = {}
    prefix = []

    def execute(command):
        nonlocal obs
        result = step(command)
        obs = result.observation
        prefix.append(command)
        return result

    locations = named_locations(obs)
    appliance = next((name for name in locations if category(name) == "microwave"), None)
    surfaces = [name for name in locations if category(name) == "countertop"]
    if not appliance or not surfaces:
        return recipes
    nearby, opened = Atom("At", (appliance,)), Atom("Open", (appliance,))
    appliance_scope = (("appliance_class", "microwave"),)
    counter_scope = (("receptacle_class", "countertop"),)
    recipes["NavigateTo"] = Recipe("NavigateTo", (), (), (), nearby, f"go to {appliance}",
                                    (("$r", appliance),), appliance_scope)
    execute(f"go to {appliance}")
    if obs.detect(opened) is Truth.FALSE:
        recipes["ManipulateContainer"] = Recipe("ManipulateContainer", tuple(prefix), requirements(nearby),
                                                requirements(nearby), opened, f"open {appliance}",
                                                (("$r", appliance),), appliance_scope)
        execute(f"open {appliance}")
    for surface in surfaces[:4]:
        execute(f"go to {surface}")
        objects = sorted(atom.args[0] for atom, value in obs.facts if atom.name == "In" and atom.args[1] == surface
                         and value is Truth.TRUE and category(atom.args[0]) in {"apple", "potato", "tomato", "egg"})
        if not objects:
            continue
        obj = objects[0]
        if execute(f"take {obj} from {surface}").terminated:
            break
        held, heated = Atom("Holding", (obj,)), Atom("Heated", (obj,))
        execute(f"go to {appliance}")
        execute(f"examine {obj}")
        if obs.permits((*requirements(nearby, held), (heated, Truth.FALSE))):
            recipes["TransformObject"] = Recipe("TransformObject", tuple(prefix), requirements(nearby, held),
                                                requirements(nearby, held), heated, f"heat {obj} with {appliance}",
                                                (("$r", appliance), ("$o", obj)), appliance_scope)
        execute(f"go to {surface}")
        beside, inside = Atom("At", (surface,)), Atom("In", (obj, surface))
        if obs.permits((*requirements(beside, held), (inside, Truth.FALSE))):
            recipes["TransferObject"] = Recipe("TransferObject", tuple(prefix), requirements(beside, held),
                                               requirements(beside), inside, f"move {obj} to {surface}",
                                               (("$r", surface), ("$o", obj)), counter_scope)
        break
    return recipes


def task_episode(adapter, key, maximum):
    obs = adapter.reset(key)
    goal = TaskGoal.parse(obs.text)
    planner = BackwardPlanner()
    seen, tried = set(), set()
    reward = 0
    for _ in range(maximum):
        command = None
        goals = list(goal.subgoals(obs))
        for subgoals in goals:
            if not subgoals:
                continue
            atom = next((candidate for candidate in subgoals if obs.detect(candidate) is not Truth.TRUE), None)
            if atom:
                option = planner.select(atom, obs)
                if option and (obs.facts, option.command) not in tried:
                    command = option.command
                    break
        if command is None:
            nearby = next((name for name in named_locations(obs) if obs.detect(Atom("At", (name,))) is Truth.TRUE), None)
            if nearby and category(nearby) in OPENABLE and obs.detect(Atom("Open", (nearby,))) is Truth.FALSE:
                command = f"open {nearby}"
            else:
                target = next((name for name in named_locations(obs) if name not in seen), None)
                if target is None:
                    break
                command = f"go to {target}"
                seen.add(target)
        tried.add((obs.facts, command))
        result = adapter.step(command)
        reward, obs = result.reward, result.observation
        if result.terminated or result.truncated:
            break
    return reward


def work(protocol, game, job, limit, cache="disk", repetitions=1):
    ledger = InteractionLedger(limit)
    opening = episode_factory(split_for(protocol), protocol["corpus"]["root"], ledger, roles={"development"},
                              limit=60, cache=cache)
    previous = CACHE_STATS.copy()
    samples, reward = [], 0

    def open_training():
        return opening(game, "development", "training")

    if job == "task":
        adapter = open_training()
        try:
            reward = task_episode(adapter, f"task:{game}", limit)
        finally:
            adapter.close()
    else:
        adapter = open_training()
        try:
            recipes = kitchen_recipes(adapter.reset, adapter.step, f"prep:{game}")
        finally:
            adapter.close()
        for repeat in range(repetitions):
            for recipe in recipes.values():
                if ledger.remaining("training") < len(recipe.prefix) + 1:
                    break
                adapter = open_training()
                try:
                    obs = adapter.reset(f"sample:{game}:{repeat}:{recipe.family}")
                    for command in recipe.prefix:
                        obs = adapter.step(command).observation
                    if not obs.permits((*recipe.start, *recipe.hold, (recipe.target, Truth.FALSE))):
                        continue
                    result = adapter.step(recipe.command)
                    if result.observation.detect(recipe.target) is Truth.TRUE and result.observation.permits(recipe.hold):
                        samples.append((recipe, obs))
                finally:
                    adapter.close()
    return dict(ledger=ledger.snapshot(), events=ledger.events, samples=samples, reward=reward,
                cache=dict(CACHE_STATS - previous), pid=os.getpid())
