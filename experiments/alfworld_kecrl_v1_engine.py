"""Bounded eight-arm native development integration, never a final launcher."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import torch

from experiments.alfworld_kecrl_baselines_v1 import METHODS, CausalHRL, make_arm
from experiments.alfworld_kecrl_planner_v1 import AcquisitionScheduler, BackwardPlanner, category, named_locations
from experiments.alfworld_kecrl_skills_v1 import CommandPolicy, Decision, SkillEvolution, compute_device
from experiments.alfworld_kecrl_v1_evaluator import DRAFT, audit, digest
from experiments.alfworld_kecrl_v1_gates import (
    OpenProbePlan, QualificationCase, QualificationGate, QualificationRegistry, SceneSplit, ScopedOpenKnowledge, _probe_pair,
)
from experiments.alfworld_kecrl_v1_smoke import PROBE_GAME, PROBE_PREFIX, SMOKE_GAME
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger, Truth
from src.skills.contracts import ImplementationContract, TransitionRequest
from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig, SPI, SPT


SECOND_GAME = "train/pick_and_place_simple-CellPhone-None-Desk-305/trial_T20190907_230951_698317/game.tw-pddl"
QUAL_GAME = "train/pick_and_place_simple-Pencil-None-Desk-309/trial_T20190909_021158_861942/game.tw-pddl"
CAPS = dict(probe=100, training=168, qualification=12, reuse=12)
DESK = Atom("At", ("desk 1",))
NAV_SCOPE = {"receptacle_class": "desk"}


def navigation_spi(position, version):
    spec = dict(name="At", args=["$r"], value=True)
    contract = ImplementationContract((), (), (spec,), {}, {}, {}, NAV_SCOPE)
    request = TransitionRequest((), spec, {}, NAV_SCOPE, {})
    return SPI(f"nav-smoke-{position}", "NavigateTo", "nav", str(version),
               {"r": "desk 1"}, request, contract, {}, {}, {})


def discover_heat_plans(root, split, ledger, open_episode):
    plans = []
    for floor in (1, 4, 7):
        games = sorted((root / "train").glob(f"pick_heat_then_place_in_recep-*-{floor}/*/game.tw-pddl"))
        for path in games[:2]:
            game = path.relative_to(root).as_posix()
            split.validate(game, "knowledge_acquisition")
            if ledger.remaining("probe") < 24:
                return plans
            adapter = open_episode(game, "knowledge_acquisition", "probe")
            plan = None
            try:
                obs = adapter.reset(f"discover-{floor}")
                locations = named_locations(obs)
                microwave = next((item for item in locations if category(item) == "microwave"), None)
                if microwave is None:
                    continue
                for surface in [item for item in locations if category(item) in {"countertop", "sinkbasin"}][:4]:
                    obs = adapter.step(f"go to {surface}").observation
                    objects = [atom.args[0] for atom, value in obs.facts if atom.name == "In"
                               and atom.args[1] == surface and value is Truth.TRUE and category(atom.args[0]) in {"apple", "potato", "tomato", "egg"}]
                    if objects:
                        subject = objects[0]
                        prefix = (f"go to {surface}", f"take {subject} from {surface}", f"go to {microwave}", f"examine {subject}")
                        plan = OpenProbePlan(game, prefix, subject, microwave, "heat")
                        break
            finally:
                adapter.close()
            if plan:
                plans.append(plan)
                break
    return plans


def train_position(open_episode, ledger, oracle, arm, skills, game, position, goal, prefix):
    models = {}
    experience = defaultdict(list)
    for repeat in range(18 if position < 2 else 10):
        if ledger.remaining("training") < 9:
            break
        adapter = open_episode(game, "development", "training")
        recent = defaultdict(list)
        try:
            obs = adapter.reset(f"dev-{position}-{repeat}")
            placement = position == 0 and repeat >= 14
            episode_goal = Atom("In", ("alarmclock 2", "desk 1")) if placement else goal
            preparation = ("go to sidetable 1",) if placement else prefix
            for command in preparation:
                obs = adapter.step(command).observation
            attempted = set()
            for _ in range(5):
                if obs.detect(episode_goal) is Truth.TRUE:
                    break
                operator = oracle.select(episode_goal, obs)
                alternatives = [item for item in oracle.operators(episode_goal, obs)
                                if obs.permits((*item.start, *item.hold)) and item.command not in attempted]
                if operator and operator.command not in attempted and operator not in alternatives:
                    alternatives.append(operator)
                operator = arm.proposal(alternatives, obs)
                if operator is None:
                    break
                attempted.add(operator.command)
                family = operator.family
                if family not in models:
                    models[family] = skills.instantiate(family)
                model = models[family]
                actions, chosen = model.act(obs, operator.target, family, sample=repeat % 3 != 0)
                proposal = repeat % 3 == 0 and operator.command in actions
                if proposal:
                    chosen = actions.index(operator.command)
                before = obs
                result, outcome = oracle.execute(operator, before, adapter.step, lambda _: actions[chosen])
                if result is None:
                    break
                obs = result.observation
                shaped = 1.0 if outcome == "achieved" else -.25
                recent[family].append(Decision(before, operator.target, family, actions, chosen, shaped, proposal))
                arm.observe(operator, before, obs)
                if result.terminated or result.truncated:
                    break
        finally:
            adapter.close()
        for family, records in recent.items():
            skills.adapt(models[family], records)
            experience[family].extend(records)
    return models, experience


def persist_module(root, data, expected):
    if root is None:
        return None
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{expected}.pt"
    if sha256(data).hexdigest() != expected:
        raise ValueError("commitment does not match Module bytes")
    try:
        with path.open("xb") as output:
            output.write(data)
        path.chmod(0o444)
    except FileExistsError:
        if digest(path) != expected or path.stat().st_mode & 0o222:
            raise PermissionError("refusing to replace a registered Module")
    return str(path)


def run_arm(name, protocol, device, checkpoint_root=None):
    seed = protocol["seeds"][0]
    if device.type == "cuda":
        torch.manual_seed(seed)
    else:
        torch.random.default_generator.manual_seed(seed)
    use_knowledge, use_skill = METHODS[name]
    started = perf_counter()
    arm = make_arm(name)
    root = Path(protocol["corpus"]["root"])
    split = SceneSplit(protocol["corpus"]["floorplans"], {task["family"] for task in protocol["tasks"]})
    ledger = InteractionLedger(1200)
    open_episode = split.factory(root, ledger, allowed_roles={"development", "qualification", "knowledge_acquisition"},
                                 episode_limit=10, noise_seed=seed)
    config = {**protocol["knowledge"]["statistics"], "n_min": 1, "confidence": .5, "tau_reject": .55, "tau_confirm": .60}
    banks = {"microwave": ScopedOpenKnowledge(dict(appliance_class="microwave", window_steps=1), config,
                                             digest(DRAFT), digest("experiments/alfworld_kecrl_v1_gates.py"))} if use_knowledge else {}
    planner = BackwardPlanner(banks, alternative_open_rule=arm.absent_parent_witness if isinstance(arm, CausalHRL) else None)
    skills = SkillEvolution(device, evolve=use_skill)
    library = InMemoryQualifiedSkillLibrary(SPT("nav", "NavigateTo", "0", {}), QualificationConfig())
    registry = QualificationRegistry()
    committed = {}
    probe_rows = []
    native_reuse = []
    for position, (game, goal, prefix) in enumerate(((SMOKE_GAME, DESK, ()), (SECOND_GAME, DESK, ()),
                                                     (PROBE_GAME, Atom("Heated", ("apple 3",)), PROBE_PREFIX))):
        with ledger.position(CAPS):
            ledger.events.append(dict(event="position", position=position))
            arm.begin_task()
            models, experience = train_position(open_episode, ledger, planner, arm, skills, game, position, goal, prefix)
            if position == 2 and (use_knowledge or isinstance(arm, CausalHRL)):
                plans = discover_heat_plans(root, split, ledger, open_episode)
                if plans and use_knowledge:
                    scheduler = AcquisitionScheduler(planner, split, open_episode, ledger, plans)
                    for result in scheduler.resolve():
                        probe_rows.append(dict(witness=result.counterexample, cost=result.cost, digest=result.receipt))
                elif plans:
                    for plan in plans:
                        result = _probe_pair(open_episode, ledger, plan, "knowledge_acquisition")
                        arm.intervention("microwave", control=result.control_witness, contrast=result.counterexample)
                        probe_rows.append(dict(witness=result.counterexample, cost=result.cost, digest=result.receipt))
            if position < 2 and "NavigateTo" in models:
                spi = navigation_spi(position, skills.versions["NavigateTo"])
                weights = models["NavigateTo"].frozen()
                ref = sha256(weights).hexdigest()
                ledger.events.append(dict(event="candidate", spi=spi.spi_id, key=spi.spi_id, sha256=ref))
                case = QualificationCase(QUAL_GAME, (), (), (), DESK, (("$r", "desk 1"),), tuple(NAV_SCOPE.items()))
                gate = QualificationGate(split, open_episode, (case,), library, ledger=ledger, registry=registry)

                def factory(data):
                    controller = CommandPolicy.from_frozen(data, device).eval().requires_grad_(False)
                    return lambda obs: selected(controller, obs)

                module = gate.qualify(spi, weights, factory)
                if module:
                    committed[module.module_id] = ref
                    artifact = persist_module(checkpoint_root, registry.module_weights(module.module_id), ref)
                    ledger.events.append(dict(event="module", spi=spi.spi_id, module=module.module_id, sha256=ref, artifact=artifact))
                implementation = library.request_implementation(spi.transition_request)
                adapter = open_episode(game, "development", "reuse")
                try:
                    obs = adapter.reset(f"reuse-{position}")
                    if implementation.module_id:
                        command = factory(registry.module_weights(implementation.module_id))
                        result = adapter.step(command(obs))
                        outcome = "success" if result.reward == 1 else "unknown"
                        native_reuse.append(result.observation.detect(DESK) is Truth.TRUE)
                    else:
                        outcome = "unknown"
                    ledger.events.append(dict(event="score", episode=adapter._episode, outcome=outcome,
                                              task=f"smoke-{position}", snapshot="online"))
                finally:
                    adapter.close()
            ledger.events.append(dict(event="snapshot", modules=committed.copy()))
            skills.commit_sources(position, experience)
    run = dict(method=name, mode="development_smoke", seed=seed, fp_rate=0, caps=CAPS,
               device=str(device), seconds=perf_counter() - started, ledger=ledger.snapshot(), events=ledger.events,
               runtime=dict(torch=str(torch.__version__), python=platform.python_version(),
                            cuda_uuid=os.environ.get("CUDA_VISIBLE_DEVICES") if device.type == "cuda" else None,
                            device_name=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                            cpu_threads=torch.get_num_threads()),
               optimizer_steps=skills.optimizer_steps, optimizer=dict(name="Adam", learning_rate=skills.learning_rate,
                                                                       entropy=0.01, sampled_failure_reward=-.25),
               spt_versions=skills.versions, native_navigation_reuse=native_reuse,
               baseline_updates=arm.updates, probes=probe_rows,
               knowledge={scope: bank.evolution.to_dict() for scope, bank in banks.items()})
    run["audit"] = audit(run, protocol)
    return run


def selected(model, obs):
    actions, chosen = model.act(obs, DESK, "NavigateTo")
    return actions[chosen]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "gpu1"), default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = Path("results/alfworld-kecrl-v1").resolve()
    if not args.output.resolve().is_relative_to(base) or args.output.exists():
        raise PermissionError("output must be new ALFWorld evidence")
    device = compute_device(args.device)
    torch.set_num_threads(1)
    proto = json.loads(DRAFT.read_text())
    checkpoint_root = Path("checkpoints/alfworld-kecrl-v1") / args.output.stem
    runs = []
    for name in METHODS:
        result = run_arm(name, proto, device, checkpoint_root)
        runs.append(result)
        print(name, result["audit"], result["optimizer_steps"], "seconds", round(result["seconds"], 2), flush=True)
    with args.output.open("x") as output:
        json.dump(runs, output, indent=2)


if __name__ == "__main__":
    main()
