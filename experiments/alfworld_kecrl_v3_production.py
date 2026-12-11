"""Online, centrally learned ALFWorld schedule. Training cannot open final data."""

import argparse
from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
from time import monotonic

from experiments.alfworld_kecrl_baselines_v1 import CausalHRL, METHODS, make_arm
from experiments.alfworld_kecrl_planner_v1 import AcquisitionScheduler, BackwardPlanner, OPENABLE, TaskGoal, category, named_locations, operator
from experiments.alfworld_kecrl_v1_evaluator import digest, verify_freeze
from experiments.alfworld_kecrl_v1_gates import (
    OpenProbePlan, QualificationGate, QualificationRegistry, ScopedOpenKnowledge, _probe_pair,
)
from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint, durable_write
from experiments.alfworld_kecrl_v3_engine import _case, _contract, checkpoint_state, restore_state
from experiments.alfworld_kecrl_v3_workers import Recipe, cpu_worker, split_for
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ROLES, Atom, InteractionLedger, PublicDetector, PublicObservation, Truth, native_command
from src.environments.alfworld_kecrl_adapter_v3 import encoded, episode_factory


ROOT = Path(__file__).resolve().parents[1]
FREEZE = ROOT / "configs/alfworld_kecrl_v1_formal_freeze_v35_2026-12-12.json"
PARENT = ROOT / "configs/alfworld_kecrl_v1_formal_freeze_phase3_2026-12-12.json"
CHECKPOINTS = Path("checkpoints/alfworld-kecrl-v1")
GPU1 = "GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff"
HASH = re.compile(r"[a-f0-9]{64}\Z")
PROBE_SCOPES = {
    "pick_heat_then_place_in_recep": "microwave",
    "pick_cool_then_place_in_recep": "fridge",
}


def local_path(path, allowed):
    path = Path(path)
    absolute = path if path.is_absolute() else ROOT / path
    if ".." in absolute.parts or not any(absolute.is_relative_to(ROOT / base) for base in allowed):
        raise PermissionError("path is outside the permitted NVMe namespace")
    check = ROOT
    for part in absolute.relative_to(ROOT).parts:
        check = check / part
        if check.is_symlink():
            raise PermissionError("symlink rejected at payload boundary")
    return absolute


def pinned_json(path, expected):
    if type(expected) is not str or not HASH.fullmatch(expected):
        raise PermissionError("an independent SHA-256 pin is mandatory")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != expected:
        raise PermissionError("payload does not match its independent pin")
    return json.loads(raw)


def cell_key(method, seed, order, rate, detector):
    return f"{method}:{seed}:{order}:{rate:g}:{detector}"


def cells(config):
    return {cell_key(row["method"], seed, row["order"], row["fp_rate"], row["detector"])
            for row in config["matrix"] for seed in config["protocol"]["seeds"]}


def load_binding(path, binding_sha, freeze_sha):
    config = verify_freeze(FREEZE, freeze_sha)
    data = pinned_json(local_path(path, ("configs", "results/alfworld-kecrl-v1")), binding_sha)
    if (data.get("freeze_sha256") != freeze_sha or data.get("status") != "authorized"
            or data.get("schema") != "alfworld-v35-central-binding"):
        raise PermissionError("central authorization is missing or bound to another freeze")
    final_reference = data.get("sealed_final_manifest")
    if (type(final_reference) is not dict or set(final_reference) != {"path", "sha256"}
            or type(final_reference["path"]) is not str or type(final_reference["sha256"]) is not str
            or not HASH.fullmatch(final_reference["sha256"])):
        raise PermissionError("central binding must commit an opaque final manifest reference")
    if set(data["runs"]) != cells(config):
        raise PermissionError("central binding must name each exact frozen cell and seed")
    paired = {}
    for row in config["matrix"]:
        for seed in config["protocol"]["seeds"]:
            key = cell_key(row["method"], seed, row["order"], row["fp_rate"], row["detector"])
            manifest = data["runs"][key]
            signature = sha256(encoded(manifest)).hexdigest()
            if paired.setdefault(seed, signature) != signature:
                raise PermissionError("scene and intervention binding must be identical across paired cells")
    return config, data


def game_path(protocol, game, role, expected):
    if role == "final_test":
        raise PermissionError("training cannot access the final payload")
    split_for(protocol).validate(game, role)
    path = local_path(Path(protocol["corpus"]["root"]) / game, (Path(protocol["corpus"]["root"]) / "train",))
    if not isinstance(expected, str) or not HASH.fullmatch(expected) or digest(path) != expected:
        raise PermissionError("training scene payload differs from the central binding")
    return path


def worker(connection, protocol, rate, seed):
    cpu_worker()
    adapter = None
    reference = PublicDetector()
    try:
        while True:
            operation, payload = connection.recv()
            if operation == "quit":
                return
            if operation == "reset":
                if adapter:
                    adapter.close()
                game, key = payload
                ledger = InteractionLedger(60)
                opening = episode_factory(split_for(protocol), protocol["corpus"]["root"], ledger,
                                          roles={"development"}, limit=60, rate=rate, seed=seed)
                adapter = opening(game, "development", "training")
                obs = adapter.reset(key)
                reference.reset(key)
                reference.observe(obs.text)
                connection.send(("ok", obs.detector_only()))
            elif operation == "step":
                result = adapter.step(payload)
                clean = reference.observe(result.observation.text, payload)
                negative = [atom for atom, value in clean.facts if value is Truth.FALSE]
                measured = [len(negative), sum(result.observation.detect(atom) is Truth.TRUE for atom in negative)]
                connection.send(("ok", (replace(result, observation=result.observation.detector_only()), measured)))
            else:
                raise ValueError("unsupported rollout IPC")
    except EOFError:
        pass
    except Exception as error:
        connection.send(("error", f"{type(error).__name__}: {error}"))
    finally:
        if adapter:
            adapter.close()
        connection.close()


class Rollouts:
    def __init__(self, protocol, workers, rate, seed):
        if type(workers) is not int or not 1 <= workers <= min(32, len(os.sched_getaffinity(0))):
            raise ValueError("CPU worker limit exceeded")
        self.protocol, self.rate, self.seed, self.workers = protocol, rate, seed, workers
        self.channels = []

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for channel, process in self.channels:
            if process.is_alive():
                try:
                    channel.send(("quit", None))
                except (BrokenPipeError, EOFError):
                    pass
            channel.close()
        for _, process in self.channels:
            process.join(3)
            if process.is_alive():
                process.kill()
                process.join()

    def request(self, operation, items):
        context = mp.get_context("spawn")
        if len(items) > self.workers:
            raise ValueError("wave exceeds CPU worker cap")
        while len(self.channels) < len(items):
            channel, child = context.Pipe()
            process = context.Process(target=worker, args=(child, self.protocol, self.rate, self.seed))
            process.start()
            child.close()
            self.channels.append((channel, process))
        for index, payload in items:
            self.channels[index][0].send((operation, payload))
        responses = []
        for index, _ in items:
            state, value = self.channels[index][0].recv()
            if state != "ok":
                raise RuntimeError(value)
            responses.append(value)
        return responses


def observation_json(obs):
    return dict(text=obs.text, turn=obs.turn,
                facts=[[atom.name, list(atom.args), value.value] for atom, value in obs.facts])


def as_observation(value):
    return PublicObservation(value["text"], value["turn"],
                             tuple((Atom(name, tuple(args)), Truth(truth)) for name, args, truth in value["facts"]))


def option_json(option):
    return dict(family=option.family, command=option.command, target=[option.target.name, list(option.target.args)],
                hold=[[atom.name, list(atom.args)] for atom, _ in option.hold],
                scope=dict(option.knowledge.applicability_scope))


def replay_arm(method, events):
    arm = make_arm(method)
    for event in events:
        if event["op"] == "begin":
            arm.begin_task()
        elif event["op"] == "intervention":
            arm.intervention(event["scope"], control=event["control"], contrast=event["contrast"])
        else:
            record = event["option"]
            target = Atom(record["target"][0], tuple(record["target"][1]))
            choice = operator(record["family"], record["command"], target,
                              hold=tuple(Atom(name, tuple(args)) for name, args in record["hold"]), scope=record["scope"])
            arm.observe(choice, as_observation(event["before"]), as_observation(event["after"]))
    return arm


class Controller:
    def __init__(self, initial, planner, arm):
        self.goal = TaskGoal.parse(initial.text)
        self.planner, self.arm = planner, arm
        self.visited, self.attempted = set(), set()

    def choose(self, obs):
        options = []
        for chain in self.goal.subgoals(obs):
            goal = next((atom for atom in chain if obs.detect(atom) is not Truth.TRUE), None)
            if goal:
                choice = self.planner.select(goal, obs)
                if choice and (obs.facts, choice.command) not in self.attempted:
                    options.append(choice)
        if not options:
            near = next((name for name in named_locations(obs) if obs.detect(Atom("At", (name,))) is Truth.TRUE), None)
            if near and category(near) in OPENABLE:
                gate = (Atom("Open", (near,)), Truth.FALSE)
                command = f"open {near}"
                if obs.permits((gate,), binary=self.planner.binary) and (obs.facts, command) not in self.attempted:
                    options.extend(self.planner.operators(gate[0], obs))
            if not options:
                for name in named_locations(obs):
                    if name not in self.visited and obs.detect(Atom("At", (name,))) is not Truth.TRUE:
                        options.extend(self.planner.operators(Atom("At", (name,)), obs))
        choice = self.arm.proposal(options, obs)
        if choice:
            self.attempted.add((obs.facts, choice.command))
            if choice.target.name == "At":
                self.visited.add(choice.target.args[0])
        return choice


def online(rollouts, ledger, entries, slot, planner, arm, models, skills, arm_events, horizon):
    from experiments.alfworld_kecrl_skills_v1 import Decision

    accumulated = defaultdict(list)
    for offset in range(0, len(entries), rollouts.workers):
        wave = entries[offset:offset + rollouts.workers]
        if ledger.remaining("training") < len(wave):
            break
        episodes, requests = {}, []
        for index, row in enumerate(wave):
            key = f"{slot}:{offset + index}"
            episodes[index] = ledger.reset("development", game=row["game"], kind="training", key=key)
            requests.append((index, (row["game"], key)))
        current = dict(enumerate(rollouts.request("reset", requests)))
        controllers = {index: Controller(obs, planner, arm) for index, obs in current.items()}
        for turn in range(horizon):
            proposals, chosen = [], []
            for index, obs in sorted(current.items()):
                option = controllers[index].choose(obs)
                if option is None or len(proposals) >= ledger.remaining("training"):
                    continue
                if option.family not in models:
                    models[option.family] = skills.instantiate(option.family)
                actions, action_index = models[option.family].act(obs, option.target, option.family, sample=True)
                hinted = (slot + turn + index) % 3 == 0 and option.command in actions
                if hinted:
                    action_index = actions.index(option.command)
                ledger.charge("training", episodes[index])
                chosen.append((index, obs, option, actions, action_index, hinted, len(ledger.events) - 1))
                proposals.append((index, actions[action_index]))
            if not proposals:
                break
            following, batch = {}, defaultdict(list)
            for row, (result, measured) in zip(chosen, rollouts.request("step", proposals), strict=True):
                index, before, option, actions, selected, hint, event = row
                after = result.observation
                ledger.events[event].update(reward=result.reward, terminated=result.terminated, truncated=result.truncated,
                                            noise=measured)
                good = after.detect(option.target) is Truth.TRUE and after.permits(option.hold, binary=planner.binary)
                decision = Decision(before, option.target, option.family, actions, selected, 1. if good else -.25, hint)
                batch[option.family].append(decision)
                arm.observe(option, before, after)
                if type(arm).__name__ != "FrameworkArm":
                    arm_events.append(dict(op="observe", option=option_json(option),
                                           before=observation_json(before), after=observation_json(after)))
                if not (result.terminated or result.truncated):
                    following[index] = after
            for family, observations in batch.items():
                skills.adapt(models[family], observations)
                accumulated[family].extend(observations)
            current = following
    return accumulated


def recipe_from(value, family):
    def atom(pair):
        return Atom(pair[0], tuple(pair[1]))

    def guards(rows):
        return tuple((atom(row[:2]), Truth(row[2])) for row in rows)

    return Recipe(family, tuple(map(native_command, value["prefix"])), guards(value["start"]), guards(value["hold"]),
                  atom(value["target"]), native_command(value["command"]), tuple(sorted(value["bindings"].items())),
                  tuple(sorted(value["scope"].items())))


def qualify(protocol, opening, ledger, directory, slot, family, rows, model, version):
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy
    from experiments.alfworld_kecrl_v1_engine import persist_module
    from src.skills.models import InMemoryQualifiedSkillLibrary, QualificationConfig, SPT

    if len(rows) != 3 or ledger.remaining("qualification") < len(rows) * 60:
        raise PermissionError("qualification requires three bound cases and their full maximum cost")
    recipes = []
    for row in rows:
        game_path(protocol, row["game"], "qualification", row["sha256"])
        recipes.append(recipe_from(row["recipe"], family))
    cases = [_case(row["game"], recipe) for row, recipe in zip(rows, recipes, strict=True)]
    spi = _contract(f"v35:{slot}:{family}", recipes[0], version)
    weights = model.frozen()
    checksum = sha256(weights).hexdigest()
    ledger.events.append(dict(event="candidate", spi=spi.spi_id, key=spi.spi_id, family=family, sha256=checksum))
    library = InMemoryQualifiedSkillLibrary(SPT(family, family, str(version), {}),
                                             QualificationConfig(min_samples=3, success_threshold=2 / 3))
    gate = QualificationGate(split_for(protocol), opening, cases, library, ledger=ledger, registry=QualificationRegistry())
    reader = iter(recipes)

    def controller(data):
        goal = next(reader).target
        policy = CommandPolicy.from_frozen(data, next(model.parameters()).device).eval().requires_grad_(False)

        def act(obs):
            actions, index = policy.act(obs.detector_only(), goal, family)
            return actions[index]

        return act

    module = gate.qualify(spi, weights, controller)
    if module is None:
        return None
    artifact = persist_module(directory / "modules", weights, checksum)
    contract = spi.implementation_contract
    from dataclasses import asdict
    entry = dict(module=module.module_id, family=family, sha256=checksum, artifact=artifact,
                 contract=json.loads(encoded(asdict(contract))))
    ledger.events.append(dict(event="module", spi=spi.spi_id, **entry))
    return entry


def _compatible(entry, option):
    from itertools import permutations

    spec = entry["contract"]
    if entry["family"] != option.family or spec["applicability_scope"] != option.knowledge.applicability_scope:
        return False
    raw = [spec["start_capabilities"], spec["hold_capabilities"], spec["declared_output_capabilities"]]
    observed = [option.start, option.hold, ((option.target, Truth.TRUE),)]
    variables = sorted({arg for group in raw for item in group for arg in item["args"] if arg.startswith("$")})
    entities = sorted({arg for group in observed for atom, _ in group for arg in atom.args})
    if len(entities) > 4 or len(variables) > 4:
        return False
    for assignment in permutations(entities, len(variables)):
        binding = dict(zip(variables, assignment))
        grounded = [{(Atom(item["name"], tuple(binding.get(arg, arg) for arg in item["args"])), Truth(item["value"]))
                     for item in group} for group in raw]
        if all(left == set(right) for left, right in zip(grounded, observed, strict=True)):
            return True
    return False


def frozen_episode(adapter, key, budget, planner, arm, modules, device):
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy

    obs = adapter.reset(key).detector_only()
    controller = Controller(obs, planner, arm)
    loaded = {}
    used = set()
    ranking = sorted(modules.values(), key=lambda record: (int(record["module"].split(":")[2]), record["module"]), reverse=True)
    for _ in range(budget):
        choice = controller.choose(obs)
        if choice is None:
            break
        entry = next((record for record in ranking if _compatible(record, choice)), None)
        if entry is None:
            command = choice.command
        else:
            module = entry["module"]
            if module not in loaded:
                path = local_path(entry["artifact"], (CHECKPOINTS,))
                raw = path.read_bytes()
                if sha256(raw).hexdigest() != entry["sha256"]:
                    raise PermissionError("frozen policy digest mismatch")
                loaded[module] = CommandPolicy.from_frozen(raw, device).eval().requires_grad_(False)
            actions, index = loaded[module].act(obs, choice.target, choice.family)
            command = actions[index]
            used.add(module)
        result = adapter.step(command)
        obs = result.observation.detector_only()
        if result.terminated or result.truncated:
            return ("success" if result.reward == 1 else "failure"), sorted(used)
    return "failure", sorted(used)


def make_banks(protocol, enabled, binding_sha, prior=None):
    from src.knowledge.evolution_v2 import KnowledgeEvolutionV2

    banks = {}
    if enabled:
        for scope in ("microwave", "fridge"):
            bank = ScopedOpenKnowledge(dict(appliance_class=scope, window_steps=1), protocol["knowledge"]["statistics"],
                                       binding_sha, digest(Path(__file__)))
            if prior:
                value = prior[scope]
                bank._attempts.update({op["receipt"]["attempt_id"]: op["receipt"]
                                       for op in value["operations"] if op["event"] == "attempt"})
                bank._evidence.update({op["evidence"]["intervention_metadata"]["evidence_id"]: op["evidence"]
                                       for op in value["operations"] if op["event"] == "record"})
                bank.evolution = KnowledgeEvolutionV2.from_dict(value, authorities=[bank.authority])
            banks[scope] = bank
    return banks


def probes(protocol, opening, ledger, rows, planner, arm, scope, telemetry, arm_events, *, development=False, consumed=None):
    if scope is None or not (planner.banks or isinstance(arm, CausalHRL)):
        return
    role = "development" if development else "knowledge_acquisition"
    plans = []
    for row in rows:
        plan = OpenProbePlan(row["game"], tuple(row["prefix"]), row["object_id"], row["appliance"], row["action"])
        if category(plan.appliance) != scope:
            raise PermissionError("probe scope does not match the active task")
        game_path(protocol, plan.game, role, row["sha256"])
        if consumed is not None and plan.game in consumed:
            raise PermissionError("a bound probe game cannot be reused across slots")
        plans.append(plan)
    if consumed is not None:
        consumed.update(plan.game for plan in plans)
    if planner.banks and not development:
        scheduler = AcquisitionScheduler(planner, split_for(protocol), opening, ledger, plans)
        for kind, bank in planner.banks.items():
            scheduler.pre_refinement[kind] = {int(value["evidence"]["intervention_metadata"]["base_world_id"])
                                            for value in bank.evolution.evidence
                                            if value["proposition_id"] == "open_necessary" and value["observation"] == 0}
            fresh = {int(value["evidence"]["intervention_metadata"]["base_world_id"]) for value in bank.evolution.evidence
                     if value["proposition_id"] == "reachable_without_open_guard" and value["observation"] == 1}
            scheduler.pre_refinement[kind].difference_update(fresh)
        planner.unresolved.add(("open_necessary", scope))
        results = scheduler.resolve()
    else:
        results = []
        for plan in plans:
            if ledger.remaining("probe") >= plan.maximum_cost:
                results.append(_probe_pair(opening, ledger, plan, role))
    for result in results:
        telemetry.append(dict(scope=scope, cost=result.cost, witness=result.counterexample, digest=result.receipt,
                              development=development))
        if isinstance(arm, CausalHRL) and not development:
            arm.intervention(scope, control=result.control_witness, contrast=result.counterexample)
            arm_events.append(dict(op="intervention", scope=scope, control=result.control_witness, contrast=result.counterexample))


def validate_slots(protocol, slot_binding, order, development):
    schedule = [task for task in protocol["orders"][order] if not development or task in slot_binding]
    if set(schedule) != set(slot_binding) or not schedule:
        raise PermissionError("slot manifest does not match the frozen schedule")
    tasks = {task["id"]: task for task in protocol["tasks"]}
    used = set()
    split = split_for(protocol)
    for task in schedule:
        slot = slot_binding[task]
        if set(slot) != {"training", "qualification", "probe", "reuse"} or not slot["training"]:
            raise PermissionError("incomplete slot manifest")
        if len({row["game"] for row in slot["probe"]}) != len(slot["probe"]):
            raise PermissionError("duplicate probe in slot")
        for rows in slot["qualification"].values():
            if len(rows) != 3 or len({split.validate(row["game"], "qualification") for row in rows}) != 3:
                raise PermissionError("qualification manifest must bind three independent floorplans")
        for role, rows in (("development", [*slot["training"], *slot["reuse"]]),
                           ("qualification", [row for group in slot["qualification"].values() for row in group]),
                           ("development" if development else "knowledge_acquisition", slot["probe"])):
            for row in rows:
                game = row["game"]
                split.validate(game, role)
                if not development:
                    if game in protocol["corpus"]["excluded_smoke_games"]:
                        raise PermissionError("smoke game in a formal slot")
                    if role in {"development", "qualification"} and (
                        Path(game).parts[1].rsplit("-", 4)[0] != tasks[task]["family"]
                        or sha256(game.encode()).digest()[0] % 2 != tasks[task]["shard"]
                    ):
                        raise PermissionError("sample does not belong to the task family/shard")
        games = {row["game"] for row in slot["training"]}
        if used.intersection(games):
            raise PermissionError("a later slot may not train on an old task scene")
        used.update(games)
    return schedule


def audit_training(run, protocol, slots):
    from collections import Counter

    development = run["mode"] == "development"
    schedule = validate_slots(protocol, slots, run["order"], development)
    limit = run["development_limit"] if development else protocol["budget"]["max_steps_per_run"]
    caps = run["caps"]
    if not development:
        expected_caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}
        if caps != expected_caps:
            raise PermissionError("training spent the final evaluation reserve")
    elif (type(limit) is not int or not 1 <= limit <= 200 or set(caps) != set(COUNTERS)
          or any(type(value) is not int or value < 0 for value in caps.values())):
        raise PermissionError("unbounded diagnostics")
    phase, position, sealed = -1, -1, True
    counts, resets, per_slot = Counter(), Counter(), Counter()
    episodes, committed, accepted, reused = {}, {}, {}, set()
    outcomes, seen = defaultdict(dict), set()
    probes_spent, known, flips, snapshots = 0, 0, 0, 0
    for index, event in enumerate(run["events"]):
        kind = event["event"]
        if kind == "position":
            position += 1
            if not sealed or event["position"] != position or event["task"] != schedule[position]:
                raise PermissionError("non-consecutive or unsealed slot")
            phase, sealed = -1, False
            continue
        if sealed:
            raise PermissionError("event outside the active slot")
        active = slots[schedule[position]]
        if kind == "reset":
            role, channel, game = event["role"], event["kind"], event["game"]
            wanted = {"training": "development", "probe": "development" if development else "knowledge_acquisition",
                      "qualification": "qualification", "reuse": "development"}
            if wanted.get(channel) != role:
                raise PermissionError("unauthorized role in training ledger")
            stage = ("training", "probe", "qualification", "reuse").index(channel)
            if stage < phase:
                raise PermissionError("earlier learning stage reopened")
            phase = stage
            floor = split_for(protocol).validate(game, role)
            if channel == "qualification":
                candidate = committed.get(event["key"])
                if not candidate or candidate["slot"] != position:
                    raise PermissionError("uncommitted qualification")
                allowed = active[channel][candidate["family"]]
            else:
                allowed = active[channel]
            if game not in {row["game"] for row in allowed}:
                raise PermissionError("unbound reset")
            episodes[index] = dict(position=position, channel=channel, floor=floor, key=event["key"], steps=0, done=False, reward=0)
            resets[role] += 1
        elif kind == "step":
            epi = episodes[event["episode"]]
            if (epi["position"] != position or epi["done"] or epi["steps"] >= 60
                    or epi["channel"] != ("training", "probe", "qualification", "reuse")[phase]
                    or type(event.get("terminated")) is not bool or type(event.get("truncated")) is not bool
                    or type(event.get("reward")) is not int or event["reward"] not in (0, 1)):
                raise PermissionError("invalid native step receipt")
            channel = epi["channel"]
            epi.update(steps=epi["steps"] + 1, done=event["terminated"] or event["truncated"], reward=event["reward"])
            counts[channel] += 1
            per_slot[position, channel] += 1
            if sum(counts.values()) > limit or per_slot[position, channel] > caps[channel]:
                raise PermissionError("interaction cap exceeded")
            if channel == "training":
                eligible, corrupted = event["noise"]
                if type(eligible) is not int or type(corrupted) is not int or not 0 <= corrupted <= eligible:
                    raise PermissionError("invalid detector counters")
                known, flips = known + eligible, flips + corrupted
        elif kind == "candidate":
            spi = event["spi"]
            identity = (position, event["family"])
            if (phase > 2 or spi in committed or identity in seen or event["family"] not in active["qualification"]
                    or event["key"] != spi or not HASH.fullmatch(event["sha256"])):
                raise PermissionError("reselected or unbound candidate")
            seen.add(identity)
            committed[spi] = {**event, "slot": position}
        elif kind == "qualification_outcome":
            epi, spi = episodes[event["episode"]], event["spi"]
            if (epi["channel"] != "qualification" or epi["position"] != position or epi["key"] != spi
                    or epi["floor"] in outcomes[spi] or event["outcome"] not in {"success", "failure", "unknown", "violation"}
                    or (event["outcome"] in {"success", "failure"} and not epi["steps"])):
                raise PermissionError("non-independent qualification outcome")
            outcomes[spi][epi["floor"]] = event["outcome"]
        elif kind == "module":
            candidate = committed[event["spi"]]
            results = list(outcomes[event["spi"]].values())
            path = local_path(event["artifact"], (CHECKPOINTS,))
            if (phase != 2 or candidate["slot"] != position or event["module"] in accepted or event["family"] != candidate["family"]
                    or event["sha256"] != candidate["sha256"] or len(results) != 3 or results.count("success") < 2
                    or set(results) - {"success", "failure"} or path.stat().st_mode & 0o222 or digest(path) != event["sha256"]):
                raise PermissionError("unqualified Module")
            accepted[event["module"]] = {key: event[key] for key in ("module", "family", "sha256", "artifact", "contract")}
        elif kind == "score":
            episode = event["episode"]
            epi = episodes[episode]
            if (epi["channel"] != "reuse" or epi["position"] != position or episode in reused
                    or set(event["modules"]) - set(accepted)
                    or (event["outcome"] == "success") != (epi["reward"] == 1)):
                raise PermissionError("invalid reuse score")
            reused.add(episode)
        elif kind == "snapshot":
            if event["modules"] != {key: module["sha256"] for key, module in accepted.items()}:
                raise PermissionError("non-append-only Module library")
            snapshots += 1
            sealed = True
        else:
            raise PermissionError("unknown event")
    actual = dict(steps={key: counts[key] for key in COUNTERS}, resets={role: resets[role] for role in ROLES},
                  total=sum(counts.values()), limit=limit)
    probes_spent = sum(row["cost"] for row in run["probes"])
    if (not sealed or actual != run["ledger"] or counts["probe"] != probes_spent or (run["fp_rate"] == 0 and flips)
            or any(epi["channel"] == "reuse" and key not in reused for key, epi in episodes.items())):
        raise PermissionError("training ledger totals do not match the independent replay")
    if run.get("sealed"):
        if snapshots != len(schedule) or len(run["snapshots"]) != snapshots:
            raise PermissionError("training seal missing slots")
        previous = 0
        trace = run["arm_events"]
        for task, logged, view in zip(schedule, (event for event in run["events"] if event["event"] == "snapshot"),
                                      run["snapshots"], strict=True):
            cursor = view["arm_events"]
            knowledge = view["knowledge"]
            if (set(view) != {"task", "modules", "arm_events", "knowledge"} or view["task"] != task
                    or type(cursor) is not int or not previous < cursor <= len(trace)
                    or trace[previous]["op"] != "begin" or any(event["op"] == "begin" for event in trace[previous + 1:cursor])
                    or set(knowledge) - {"microwave", "fridge"}
                    or any(type(ids) is not list or set(ids) - {"open_required_prior", "open_guard_removed"}
                           for ids in knowledge.values())
                    or ({key: value["sha256"] for key, value in view["modules"].items()} != logged["modules"])
                    or any(value != accepted[key] for key, value in view["modules"].items())):
                raise PermissionError("snapshot content differs from the committed Module library")
            previous = cursor
        if previous != len(trace):
            raise PermissionError("method state cannot be updated beyond the final snapshot")
    return dict(slots=snapshots, totals=actual, fp_eligible=known, fp_flipped=flips, modules=len(accepted))


def run_training(protocol, method, seed, order, fp_rate, slot_binding, *, detector, binding_sha, freeze_sha,
                 device, directory, workers, development_limit=None, stop_after=None):
    import torch
    from experiments.alfworld_kecrl_skills_v1 import SkillEvolution

    development = development_limit is not None
    if (method not in METHODS or seed not in protocol["seeds"] or order not in protocol["orders"]
            or fp_rate not in protocol["noise"]["fp_rates"] or detector not in {"trivalent", "closed_world"}):
        raise ValueError("run is outside the allowed axes")
    schedule = validate_slots(protocol, slot_binding, order, development)
    caps = (dict(training=60, probe=20, qualification=0, reuse=20) if development else
            {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600})
    limit = development_limit if development else protocol["budget"]["max_steps_per_run"]
    if development and not 1 <= limit <= 200:
        raise ValueError("development smoke must be bounded to 200 steps")
    key = cell_key(method, seed, order, fp_rate, detector)
    directory = local_path(directory, (CHECKPOINTS,))
    torch.manual_seed(seed) if device.type == "cuda" else torch.random.default_generator.manual_seed(seed)
    skills = SkillEvolution(device, evolve=METHODS[method][1])
    ledger = InteractionLedger(limit)
    checkpoint = SlotCheckpoint(directory, dict(cell=key, binding=string_hash(binding_sha), freeze=string_hash(freeze_sha),
                                                workers=workers, device=str(device), mode="development" if development else "formal"))
    state = checkpoint.restore()
    modules, arm_events, snapshots, telemetry, consumed = {}, [], [], [], set()
    start, elapsed = 0, 0.
    if state:
        restore_state(state, skills, ledger)
        modules, arm_events, snapshots, telemetry = (state[field] for field in ("modules", "arm_events", "snapshots", "probes"))
        consumed = set(state["probe_games"])
        start, elapsed = state["slots"], state["seconds"]
        audit_training(dict(mode="development" if development else "formal", order=order, fp_rate=fp_rate,
                            development_limit=development_limit, caps=caps, events=ledger.events,
                            ledger=ledger.snapshot(), probes=telemetry), protocol, slot_binding)
    banks = make_banks(protocol, METHODS[method][0], binding_sha, state["banks"] if state else None)
    arm = replay_arm(method, arm_events)
    planner = BackwardPlanner(banks, binary=detector == "closed_world",
                              alternative_open_rule=arm.absent_parent_witness if isinstance(arm, CausalHRL) else None)
    split = split_for(protocol)
    root = protocol["corpus"]["root"]
    clean = episode_factory(split, root, ledger, roles={"development", "qualification", "knowledge_acquisition"}, limit=60)
    noisy = episode_factory(split, root, ledger, roles={"development"}, limit=60, rate=fp_rate, seed=seed)
    tasks = {task["id"]: task for task in protocol["tasks"]}
    end = min(len(schedule), stop_after if stop_after is not None else len(schedule))
    if end < start:
        raise PermissionError("cannot roll back the committed slot cursor")
    with Rollouts(protocol, workers, fp_rate, seed) as rollouts:
        for position in range(start, end):
            task = schedule[position]
            slot = slot_binding[task]
            time_start = monotonic()
            checkpoint.start(position, caps)
            with ledger.position(caps):
                ledger.events.append(dict(event="position", position=position, task=task))
                arm.begin_task()
                arm_events.append(dict(op="begin"))
                for row in slot["training"]:
                    game_path(protocol, row["game"], "development", row["sha256"])
                models = {}
                horizon = 16 if development else protocol["budget"]["max_episode_steps"]
                experience = online(rollouts, ledger, slot["training"], position, planner, arm, models, skills, arm_events, horizon)
                scope = PROBE_SCOPES.get(tasks[task]["family"])
                probes(protocol, clean, ledger, slot["probe"], planner, arm, scope, telemetry, arm_events,
                       development=development, consumed=consumed)
                for family, cases in sorted(slot["qualification"].items()):
                    if family in models:
                        module = qualify(protocol, clean, ledger, directory, position, family, cases, models[family], skills.versions[family])
                        if module:
                            modules[module["module"]] = module
                for repeat, row in enumerate(slot["reuse"]):
                    budget = min(60, ledger.remaining("reuse"))
                    if budget <= 0:
                        break
                    game_path(protocol, row["game"], "development", row["sha256"])
                    adapter = noisy(row["game"], "development", "reuse")
                    try:
                        outcome, used = frozen_episode(adapter, f"reuse:{task}:{repeat}", budget, planner, arm, modules, device)
                        ledger.events.append(dict(event="score", episode=adapter._episode, outcome=outcome, modules=used))
                    finally:
                        adapter.close()
                skills.commit_sources(position, experience)
                ledger.events.append(dict(event="snapshot", modules={key: value["sha256"] for key, value in modules.items()}))
                snapshots.append(dict(task=task, modules=modules.copy(), arm_events=len(arm_events),
                                      knowledge={scope: list(bank.evolution.confirmed_mechanism_ids()) for scope, bank in banks.items()}))
            elapsed += monotonic() - time_start
            state = checkpoint_state(skills, ledger, modules, position + 1, elapsed)
            state.update(arm_events=arm_events, snapshots=snapshots, probes=telemetry, probe_games=sorted(consumed),
                         banks={scope: bank.evolution.to_dict() for scope, bank in banks.items()})
            checkpoint.seal(state)
    result = dict(mode="development" if development else "formal", development_limit=development_limit, caps=caps,
                  cell=key, method=method, seed=seed, order=order, fp_rate=fp_rate, detector=detector,
                  binding_sha256=binding_sha, freeze_sha256=freeze_sha, sealed=end == len(schedule),
                  snapshots=snapshots, events=ledger.events, ledger=ledger.snapshot(), arm_events=arm_events,
                  probes=telemetry, seconds=elapsed, updates=skills.optimizer_steps,
                  bank_status={scope: bank.evolution.to_dict() for scope, bank in banks.items()})
    result["audit"] = audit_training(result, protocol, slot_binding)
    if result["sealed"]:
        durable_write(directory / "training-seal.json", encoded(result), exclusive=True)
    return result


def string_hash(value):
    if type(value) is not str or not HASH.fullmatch(value):
        raise ValueError("SHA-256 required")
    return value


def run(method, seed, order, fp_rate, manifest_binding_path, *, detector, binding_sha, freeze_sha, workers, directory, stop_after=None):
    from experiments.alfworld_kecrl_skills_v1 import compute_device
    from experiments.alfworld_kecrl_v3_supervisor import require_supervisor

    require_supervisor(workers)
    config, binding = load_binding(manifest_binding_path, binding_sha, freeze_sha)
    key = cell_key(method, seed, order, fp_rate, detector)
    if key not in cells(config):
        raise PermissionError("requested cell not authorized")
    return run_training(config["protocol"], method, seed, order, fp_rate, binding["runs"][key],
                        detector=detector, binding_sha=binding_sha, freeze_sha=freeze_sha, device=compute_device("gpu1"),
                        directory=directory, workers=workers, stop_after=stop_after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("seed", type=int)
    parser.add_argument("order", choices=("default", "reverse"))
    parser.add_argument("fp_rate", type=float)
    parser.add_argument("manifest_binding_path")
    parser.add_argument("--detector", choices=("trivalent", "closed_world"), default="trivalent")
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--stop-after", type=int)
    opts = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    summary = run(opts.method, opts.seed, opts.order, opts.fp_rate, opts.manifest_binding_path, detector=opts.detector,
                  binding_sha=opts.binding_sha, freeze_sha=opts.freeze_sha, workers=opts.workers,
                  directory=opts.directory, stop_after=opts.stop_after)
    print(json.dumps(summary["audit"], indent=2))
