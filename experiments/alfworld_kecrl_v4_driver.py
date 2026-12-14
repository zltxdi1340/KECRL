"""Versioned bound-policy runtime and CPU development admission gate."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from base64 import b64encode
from hashlib import sha256
import json
import multiprocessing
import os
from pathlib import Path
import re
import tempfile
from time import monotonic

import torch

from experiments.alfworld_kecrl_baselines_v1 import METHODS, make_arm
from experiments.alfworld_kecrl_planner_v1 import TaskGoal, category, named_locations
from experiments.alfworld_kecrl_skills_v1 import CommandPolicy, Decision, SkillEvolution
from experiments.alfworld_kecrl_v1_evaluator import digest
from experiments.alfworld_kecrl_v3_production import (CHECKPOINTS, ROOT, game_path, local_path, make_banks,
                                                       observation_json, option_json, probes, replay_arm)
from experiments.alfworld_kecrl_v3_workers import eligible_games, split_for
from experiments.alfworld_kecrl_v36_custody import landlock, runtime_imports
from experiments.alfworld_kecrl_v37_production import surface_banks, surface_probes
from experiments.alfworld_kecrl_v38_custody import run_directory, stage1_binding
from experiments.alfworld_kecrl_v4_control import APPLIANCES, OUTPUT, InstanceDetector, atom, choices, dispatch, qualify, request, route
from src.environments.alfworld_kecrl_adapter_v1 import COUNTERS, ENTITY, InteractionLedger, Truth
from src.environments.alfworld_kecrl_adapter_v3 import INSTALL, cache_identity, encoded, episode_factory


CONFIG = ROOT / "configs/alfworld_kecrl_v4_protocol.json"


class BoundPolicy(CommandPolicy):
    # Reserve non-colliding coordinates for requested/selected verbs and role slots.
    verbs = (*OUTPUT, "close", "look", "inventory", "examine")
    scopes = ("navigable", "fixed_surface", "openable_container", "appliance")

    @staticmethod
    def features(obs, goal, family, actions):
        rows = torch.zeros((len(actions), 256), dtype=torch.float32)
        verbs = BoundPolicy.verbs
        operation = verbs.index(goal.key.operation)
        scope = BoundPolicy.scopes.index(goal.key.scope)
        actors = (goal.obj, goal.receptacle, goal.lamp)
        states = (obs.detect(atom("At", goal.receptacle)), obs.detect(atom("Open", goal.receptacle)),
                  obs.detect(atom("Holding", goal.obj)) if goal.obj else Truth.UNKNOWN,
                  obs.detect(atom("In", goal.obj, goal.receptacle)) if goal.obj else Truth.UNKNOWN,
                  obs.detect(goal.target))
        rows[:, 96 + operation] = 1
        rows[:, 104 + scope] = 1
        for slot, value in enumerate(states):
            rows[:, 108 + slot * 3 + (Truth.FALSE, Truth.UNKNOWN, Truth.TRUE).index(value)] = 1
        for i, action in enumerate(actions):
            verb = verbs.index(action.split()[0])
            rows[i, operation * len(verbs) + verb] = 1
            rows[i, 123 + verb] = 1
            for slot, entity in enumerate(re.findall(ENTITY, action)[:2]):
                role = actors.index(entity) if entity in actors else 3
                rows[i, 135 + 4 * slot + role] = 1
        return rows

    def select(self, obs, req, actions):
        with torch.inference_mode():
            return actions[int(self.logits(obs, req, req.key.family, actions).argmax())]


class BoundSkills(SkillEvolution):
    def __init__(self, device, *, evolve, policy_type=BoundPolicy):
        super().__init__(device, evolve=evolve)
        self.policy_type = policy_type
        self.priors = {family: policy_type().to(device) for family in self.priors}

    def instantiate(self, family):
        return self.policy_type.from_frozen(self.priors[family].frozen(), self.device)


@dataclass(frozen=True)
class Example:
    game: str
    floor: int
    prefix: tuple[str, ...]
    operation: str
    r: str
    obj: str = ""
    lamp: str = ""
    terminal: bool = False


def open_public(protocol, ledger, game, role, kind):
    if role not in {"development", "qualification"}:
        raise PermissionError("development replay has no other scene roles")
    path = Path(protocol["corpus"]["root"]) / game
    split = split_for(protocol)
    split.validate(game, role)
    if not path.resolve(strict=True).is_relative_to(INSTALL / "data/json_2.1.1/train"):
        raise PermissionError("only train corpus is allowed")
    cache = INSTALL / "cache/sas-v2" / f"{cache_identity(path.read_bytes())}.json"
    opening = episode_factory(split, protocol["corpus"]["root"], ledger, roles={role}, limit=60,
                              cache="disk" if cache.is_file() else "memory")
    return opening(game, role, kind)


def discover(protocol, row, ledger, role, channel):
    game, floor = row["game"], row["floor"]
    game_path(protocol, game, role, row["sha256"])
    adapter = open_public(protocol, ledger, game, role, channel)
    detector = InstanceDetector()
    found, sources = {}, {}
    try:
        obs = detector.observe(adapter.reset("discovery").text)
        goal = TaskGoal.parse(obs.text)
        locations = named_locations(obs)
        if not locations:
            return []
        ordered = sorted(locations, key=lambda r: (category(r) not in APPLIANCES, r))
        for r in ordered[:40]:
            go = f"go to {r}"
            result = adapter.step(go)
            obs = detector.observe(result.observation.text, go)
            if result.terminated or result.truncated:
                break
            if obs.detect(atom("At", r)) is not Truth.TRUE:
                continue
            lidded = detector.instances.get(r) == "openable_container"
            access = (go,)
            if lidded:
                opened = f"open {r}"
                if obs.detect(atom("Open", r)) is Truth.FALSE:
                    found.setdefault(("open", detector.scope(r)), Example(game, floor, access, "open", r))
                result = adapter.step(opened)
                obs = detector.observe(result.observation.text, opened)
                if result.terminated or result.truncated:
                    break
                access += (opened,)
            scope = detector.scope(r)
            if category(r) in APPLIANCES:
                found.setdefault(("processing", APPLIANCES[category(r)]), (r, (go,)))
            for a, value in obs.facts:
                if a.name == "In" and a.args[1] == r and value is Truth.TRUE:
                    sources.setdefault(a.args[0], (r, access, scope))
    finally:
        adapter.close()
    examples = [Example(game, floor, (), "go", locations[len(locations) // 2])]
    examples.extend(value for key, value in found.items() if key[0] == "open")
    objects = sorted((o for o, (_, _, scope) in sources.items() if scope and "lamp" not in category(o)),
                     key=lambda o: (category(o) != goal.object_class, o))
    if not objects:
        return examples
    seen = set()
    for o in objects:
        source, access, scope = sources[o]
        if scope not in seen:
            examples.append(Example(game, floor, (*access, "inventory"), "take", source, o))
            # Publicly observed origin pairs avoid arbitrary cross-affordance labels.
            lift = (*access, f"take {o} from {source}")
            examples.append(Example(game, floor, lift, "move", source, o))
            seen.add(scope)
    o = objects[0]
    source, access, _ = sources[o]
    held = (*access, f"take {o} from {source}")
    for (kind, marker), value in sorted(found.items()):
        if kind == "processing" and goal.transform == OUTPUT[marker]:
            r, prefix = value
            examples.append(Example(game, floor, (*held, *prefix, f"examine {o}"), marker, r, o))
    lamps = [name for name in sources if category(name) == goal.destination_class]
    if goal.light and lamps and category(o) == goal.object_class:
        lamp = sorted(lamps)[0]
        base, prefix, _ = sources[lamp]
        examples.append(Example(game, floor, (*held, *prefix), "use", base, o, lamp, terminal=True))
    return examples


def prepare_case(protocol, case, ledger, role, kind):
    adapter = open_public(protocol, ledger, case.game, role, kind)
    detector = InstanceDetector()
    try:
        obs = detector.observe(adapter.reset("bound-case").text)
        for cmd in case.prefix:
            result = adapter.step(cmd)
            obs = detector.observe(result.observation.text, cmd)
            if result.terminated or result.truncated:
                adapter.close()
                return None
        # Qualify the public mechanism independently of an arm's possibly incorrect prior.
        req = request(case.operation, case.r, obj=case.obj, lamp=case.lamp, detector=detector,
                      known={category(case.r)})
        if req is None or not prepared_precondition(obs, req, case.terminal):
            adapter.close()
            return None
        return adapter, detector, obs, req
    except BaseException:
        adapter.close()
        raise


def prepared_precondition(obs, req, native_end):
    target = obs.detect(req.target)
    # ALFWorld's native use is idempotent ON, and affords no public initial OFF
    # reading. A successful light case requires the public effect AND native reward.
    pending = target is Truth.FALSE or target is Truth.UNKNOWN and req.key.operation == "use" and native_end
    return pending and obs.permits((*req.start, *req.hold))


def sandbox(scratch, additional=()):
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    tempfile.tempdir = str(scratch)
    runtime_imports(scratch)
    readable = [*(ROOT / part for part in ("src", "experiments")), INSTALL / ".venv",
                INSTALL / "cache", INSTALL / "data/json_2.1.1/train", Path("/usr"), Path("/proc"), Path("/sys"),
                Path("/etc"), Path("/dev/urandom"), Path("/dev/random"), Path("/dev/shm"), *additional]
    from experiments.alfworld_kecrl_v4_custody import CPU_RUNTIME
    if CPU_RUNTIME.is_dir():
        readable.append(CPU_RUNTIME)
    landlock(readable, [scratch, Path("/dev/shm"), Path("/dev/null")])


def check_ledger(ledger, *, final=False):
    episodes = {i: row for i, row in enumerate(ledger.events) if row["event"] == "reset"}
    counts = Counter(episodes[row["episode"]]["kind"] for row in ledger.events if row["event"] == "step")
    resets = Counter(row["role"] for row in episodes.values())
    totals = ledger.snapshot()
    if (any(totals["steps"][key] != counts[key] for key in COUNTERS) or totals["total"] != sum(counts.values())
            or any(value != resets[key] for key, value in totals["resets"].items())
            or (not final and resets["final_test"])
            or (final and any(row["role"] != "final_test" or row["kind"] != "reuse" for row in episodes.values()))):
        raise RuntimeError("ALFWorld ledger integrity failure")
    failed = set()
    for row in ledger.events:
        if row["event"] != "step" or episodes[row["episode"]]["kind"] != "reuse":
            continue
        receipt = row.get("v4_execution")
        if not receipt or not receipt["pre_verified"] or row["episode"] in failed:
            raise RuntimeError("reuse action missing guarded Module receipt")
        if receipt["actual_hold"] != receipt["expected_hold"]:
            failed.add(row["episode"])
    return totals


def harvest(payload):
    protocol, row, role, scratch = payload
    sandbox(scratch)
    return harvest_scene(protocol, row, role)


def harvest_scene(protocol, row, role):
    ledger = InteractionLedger(3000)
    kind = "training" if role == "development" else "qualification"
    recipes = discover(protocol, row, ledger, role, kind)
    examples = []
    for recipe in recipes:
        state = prepare_case(protocol, recipe, ledger, role, kind)
        if state is None:
            continue
        adapter, _, obs, req = state
        try:
            actions = choices(obs, req)
            examples.append((recipe, req.key, Decision(obs, req, req.key.family, actions, actions.index(req.command), 1., True)))
        finally:
            adapter.close()
    return row["game"], examples, check_ledger(ledger)


def knowledge_at(protocol, journal, cursor, binding_sha):
    method = journal["method"]
    scoped = make_banks(protocol, METHODS[method][0], binding_sha, journal["knowledge_snapshots"][cursor])
    surfaces = surface_banks(protocol, method, binding_sha, journal["surface_snapshots"][cursor])
    known = {scope for scope, bank in scoped.items() if "open_guard_removed" in bank.evolution.confirmed_mechanism_ids()}
    known.update(scope for scope, bank in surfaces.items() if bank.released())
    arm = replay_arm(method, journal["arm_events"][:journal["snapshots"][cursor]["arm_events"]])
    if hasattr(arm, "absent_parent_witness"):
        known.update(scope for scope in ("microwave", "fridge") if arm.absent_parent_witness(scope))
    return frozenset(known), arm


class ClosedWorldView:
    def __init__(self, obs):
        self.text, self.turn = obs.text, obs.turn
        self.facts = tuple((a, Truth.FALSE if value is Truth.UNKNOWN else value) for a, value in obs.facts)
        self.values = dict(self.facts)

    def detect(self, atom):
        return self.values.get(atom, Truth.FALSE)

    def permits(self, requirements):
        return all(self.detect(atom) is value for atom, value in requirements)


class PlanningView:
    def __init__(self, fp_rate, seed, key, binary):
        self.detector = InstanceDetector(fp_rate=fp_rate, noise_seed=seed)
        self.detector.reset(key)
        self.binary = binary
        self.fp = 0

    def observe(self, clean, command=None):
        noisy = self.detector.observe(clean.text, command).detector_only()
        baseline = dict(clean.facts)
        self.fp += sum(value is Truth.TRUE and baseline.get(a) is Truth.FALSE for a, value in noisy.facts)
        return ClosedWorldView(noisy) if self.binary else noisy

    def from_snapshot(self, clean):
        # Preparation caches contain public facts, at the exact episode turn.
        self.detector._turn = clean.turn
        noisy = replace(clean, facts=tuple((a, self.detector._corrupt(a, value)) for a, value in clean.facts))
        noisy = noisy.detector_only()
        return ClosedWorldView(noisy) if self.binary else noisy


def reuse_episode(adapter, key, known, arm, modules, models, *, max_steps=60, noise=None):
    detector = InstanceDetector()
    obs = detector.observe(adapter.reset(key).text)
    goal = TaskGoal.parse(obs.text)
    blocked, visited = set(), set()
    probes_out, turns = Counter(), 0
    view = PlanningView(noise[0], noise[1], key, noise[2]) if noise is not None else None
    perceived = view.observe(obs) if view else obs
    if view:
        probes_out["false_positive_observations"] = view.fp
    for _ in range(180):
        desired, search = route(goal, perceived, detector, known)
        pose = (obs.facts, tuple(sorted(detector.instances.items())))

        def eligible(candidates):
            live = []
            for req in candidates:
                if req.key not in modules:
                    probes_out[f"missing:{req.key.label}"] += 1
                elif not perceived.permits((*req.start, *req.hold)):
                    probes_out[f"guard:{req.key.label}"] += 1
                elif (pose, req) not in blocked and (req.key.operation != "go" or req.receptacle not in visited
                        or req in desired or detector.instances.get(req.receptacle) == "openable_container"
                        and obs.detect(atom("Open", req.receptacle)) is Truth.FALSE):
                    live.append(req)
            return live

        # If holding, continue its processing or placement before seeking another object.
        ready = eligible(desired)
        if not ready:
            ready = eligible(search)
        if not ready:
            return "unavailable", turns, dict(probes_out)
        options = [(req, req.option()) for req in ready]
        selected = arm.proposal([option for _, option in options], perceived)
        req = next((req for req, option in options if option is selected), None)
        if req is None:
            return "unavailable", turns, dict(probes_out)
        module = modules[req.key]
        model = models[module.digest]
        selected_actions = []

        def select(view, contract, actions):
            selected_actions.append(model.select(view, contract, actions))
            return selected_actions[-1]

        after, outcome, result = dispatch(adapter, detector, obs, req, module, select, policy_obs=perceived)
        blocked.add((pose, req))
        if result is None:
            probes_out[outcome] += 1
            if outcome == "binding_rejected":
                probes_out[f"binding:{req.key.operation}->{selected_actions[0].split()[0]}"] += 1
            continue
        turns += 1
        if view:
            perceived = view.observe(after, selected_actions[-1])
            probes_out["false_positive_observations"] = view.fp
        else:
            perceived = after
        if outcome == "hold_unverified":
            return "failure", turns, {**probes_out, "hold_unverified": 1}
        if outcome == "success" and req.key.operation == "go":
            visited.add(req.receptacle)
        if result.terminated or result.truncated:
            return ("success" if result.terminated and result.reward == 1 and outcome == "success" else "failure"), turns, dict(probes_out)
        if turns >= max_steps:
            return "failure", turns, {**probes_out, "step_limit": 1}
        obs = after
    return "failure", turns, {**probes_out, "proposal_limit": 1}


def acquire_world(protocol, opening, ledger, task, slot, planner, arm, scope, telemetry, events, surfaces, consumed=None):
    """Formal caller supplies the role-bound acquisition manifest and its ledger."""
    probes(protocol, opening, ledger, slot["probe"], planner, arm, scope, telemetry, events, consumed=consumed)
    surface_probes(protocol, opening, ledger, task, slot["surface_probe"], surfaces, telemetry)


def plan_development(frozen, gate):
    split = {role: set(floors) for role, floors in gate["floor_folds"].items()}
    if (any(len(values) != len(gate["floor_folds"][key]) for key, values in split.items())
            or len(set.union(*split.values())) != sum(map(len, split.values()))
            or not set.union(*split.values()) <= set(frozen["corpus"]["floorplans"]["development"])):
        raise PermissionError("development folds must be disjoint subsets of the published development floors")
    seed = gate["seed"]
    surface_floors = set(gate.get("surface_evaluation_floors", ()))
    if not surface_floors <= split["evaluation"]:
        raise PermissionError("dedicated placement floors must be within the evaluation fold")
    roles = {**frozen["corpus"]["floorplans"], "development": sorted(split["training"] | split["evaluation"]),
             "qualification": sorted(split["qualification"])}
    protocol = {**frozen, "corpus": {**frozen["corpus"], "floorplans": roles}}
    split_for(protocol)
    scene_root = Path(frozen["corpus"]["root"])
    plan = {slot: {} for slot in frozen["orders"]["default"]}
    official = [game for game in eligible_games(frozen, "development")]

    def rank(pair):
        return sha256(f"{seed}:{pair[1]}".encode()).digest(), pair[1]

    def row(pair):
        floor, game = pair
        path = local_path(scene_root / game, (scene_root / "train",))
        return dict(game=game, floor=floor, sha256=digest(path))

    for spec in frozen["tasks"]:
        slot = spec["id"]
        values = [pair for pair in official if Path(pair[1]).parts[1].rsplit("-", 4)[0] == spec["family"]
                  and sha256(pair[1].encode()).digest()[0] % 2 == spec["shard"]]
        train = sorted((pair for pair in values if pair[0] in split["training"]), key=rank)
        evaluation = sorted((pair for pair in values if pair[0] in split["evaluation"]
                             and (slot in gate["surface_slots"] or pair[0] not in surface_floors)), key=rank)
        if slot in gate["surface_slots"]:
            evaluation.sort(key=lambda pair: Path(pair[1]).parts[1].rsplit("-", 4)[3].lower() not in {"countertop", "sidetable"})
        qualification = [min((pair for pair in values if pair[0] == floor), key=rank)
                         for floor in gate["qualification_sources"].get(slot, ())]
        if len(train) < gate["train_per_slot"] or len(evaluation) < 2:
            raise PermissionError(f"insufficient independent development scenes for {slot}")
        evaluation = [row(pair) for pair in evaluation[:2]]
        for case in evaluation:
            dest = Path(case["game"]).parts[1].rsplit("-", 4)[3].lower()
            case["prior_subset"] = (slot in gate["thermal_slots"] or slot in gate["surface_slots"] and dest in {"countertop", "sidetable"})
        plan[slot] = dict(training=[row(pair) for pair in train[:gate["train_per_slot"]]],
                          qualification=[row(pair) for pair in qualification], evaluation=evaluation)
    paths = [row["game"] for roles in plan.values() for rows in roles.values() for row in rows]
    if len(paths) != len(set(paths)):
        raise PermissionError("development game reused across the frozen plan")
    if surface_floors and any(not any(row["prior_subset"] for row in plan[slot]["evaluation"]) for slot in gate["surface_slots"]):
        raise PermissionError("both placement slots need public fixed-surface prior cases")
    return protocol, plan


def qualify_cases(protocol, key, model, entries, ledger):
    frozen = model.frozen()
    actor = type(model).from_frozen(frozen, torch.device("cpu")).eval().requires_grad_(False)
    receipts = []
    case_by_floor = {}
    for case in entries:
        case_by_floor.setdefault(case.floor, case)
    if len(case_by_floor) < 3:
        return None, []
    candidate = Candidate(key)
    for case in list(case_by_floor.values())[:3]:
        state = prepare_case(protocol, case, ledger, "qualification", "qualification")
        if state is None:
            receipts.append((case.floor, key, "unknown"))
            continue
        adapter, detector, obs, req = state
        try:
            if req.key != key:
                outcome = "unknown"
            else:
                _, outcome, _ = dispatch(adapter, detector, obs, req, candidate, actor.select, require_native=case.terminal)
                if outcome == "binding_rejected":
                    # Independently witnessed start state, but this actor failed the skill.
                    outcome = "failure"
            receipts.append((case.floor, key, outcome))
        finally:
            adapter.close()
    return qualify(key, frozen, receipts), receipts


@dataclass(frozen=True)
class Candidate:
    key: object


def train_case(protocol, case, model, ledger, known, arm, events=None, noise=None):
    state = prepare_case(protocol, case, ledger, "development", "training")
    if state is None:
        return "unknown", None
    adapter, detector, obs, nominal = state
    try:
        req = request(case.operation, case.r, obj=case.obj, lamp=case.lamp, detector=detector, known=known)
        view = PlanningView(noise[0], noise[1], case.game, noise[2]) if noise else None
        perceived = view.from_snapshot(obs) if view else obs
        after, outcome, result = dispatch(adapter, detector, obs, req, Candidate(nominal.key), model.select,
                                          require_native=case.terminal, policy_obs=perceived)
        if result is not None:
            perceived_after = view.from_snapshot(after) if view else after
            arm.observe(req.option(), perceived, perceived_after)
            if events is not None:
                events.append(dict(op="observe", option=option_json(req.option()),
                                   before=observation_json(perceived), after=observation_json(perceived_after)))
            actions = choices(obs, req)
            return outcome, Decision(perceived, req, req.key.family, actions, actions.index(req.command),
                                     1. if outcome == "success" else -.25)
        return outcome, None
    finally:
        adapter.close()


def run_arm(payload, *, policy_type=BoundPolicy, zero_shot=False, runtime=None):
    method, protocol, plan, training, qualification, inherited, pins, gate, scratch, common = payload
    started = monotonic()
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(gate["seed"])
    if runtime is None:
        sandbox(scratch)
    else:
        scratch.mkdir(parents=True, exist_ok=True)
    ledger = InteractionLedger(pins["max_steps_per_cell"] - pins["final_reserved_reuse"] - common["total"])
    skills = BoundSkills(torch.device("cpu"), evolve=METHODS[method][1], policy_type=policy_type)
    arm = make_arm(method)
    modules, models, evaluations, admissions = {}, {}, [], []
    policy_results = Counter()
    encountered = set()
    qualification_costs = Counter()
    skipped_training = 0
    schedule = protocol["orders"]["default" if runtime is None else runtime["order"]]
    noise = None if runtime is None else runtime.get("noise")
    arm_events, snapshots, registry = [], [], {}
    for position, slot in enumerate(schedule):
        arm.begin_task()
        arm_events.append(dict(op="begin"))
        known = (frozenset(inherited[position]) if runtime is None or "acquire" not in runtime else
                 runtime["acquire"](slot, arm, ledger, arm_events))
        available = training[slot]
        keys = list(dict.fromkeys(key for _, key, _ in available))

        def admit(key, model, attempt):
            floors = {}
            for example in qualification[key]:
                floors.setdefault(example.floor, example)
            cases = list(floors.values())[:3]
            if len(cases) != 3 or sum(len(case.prefix) + 1 for case in cases) > ledger.remaining("qualification"):
                return False
            before = ledger.snapshot()["steps"]["qualification"]
            module, receipts = qualify_cases(protocol, key, model, cases, ledger)
            qualification_costs[attempt] += ledger.snapshot()["steps"]["qualification"] - before
            if receipts:
                entry = dict(slot=slot, key=key.label, floors=[r[0] for r in receipts],
                             outcomes=[r[2] for r in receipts], registered=module is not None,
                             contract=asdict(key), weight_sha256=sha256(model.frozen()).hexdigest(),
                             games=[case.game for case in cases])
                if zero_shot:
                    entry.update(attempt=attempt, prior_version=skills.versions[key.family])
                admissions.append(entry)
            if module is not None:
                modules[key] = module
                models[module.digest] = policy_type.from_frozen(module.weights, torch.device("cpu")).eval().requires_grad_(False)
                if runtime is not None:
                    registry[key.label] = dict(contract=asdict(key), weight_sha256=module.digest,
                                               weights=b64encode(module.weights).decode(), floors=list(module.floors))
            return module is not None

        if zero_shot and skills.evolve:
            eligible = [key for key in keys if key not in encountered and key in qualification
                        and skills.versions[key.family] > 0
                        and len({example.floor for example in qualification[key]}) >= 3]
            accepted = {key for key in eligible if admit(key, skills.priors[key.family], "zero_shot")}
            filtered = [row for row in available if row[1] not in accepted]
            skipped_training += len(available) - len(filtered)
            available = filtered
        encountered.update(keys)
        by_family = defaultdict(list)
        for case, key, decision in available:
            if noise:
                view = PlanningView(noise[0], noise[1], case.game, noise[2])
                decision = replace(decision, observation=view.from_snapshot(decision.observation))
            by_family[key.family].append(decision)
        policies = {}
        for family, decisions in by_family.items():
            model = skills.instantiate(family)
            for _ in range(gate["adapt_updates"]):
                skills.adapt(model, decisions)
            policies[family] = model
        native_examples = defaultdict(list)
        for case, key, _ in available:
            outcome, record = train_case(protocol, case, policies[key.family], ledger, known, arm, arm_events, noise)
            policy_results[outcome] += 1
            if record is not None:
                native_examples[key.family].append(record)
        for family, records in native_examples.items():
            by_family[family].extend(records)
            skills.adapt(policies[family], by_family[family])
        # Rows from the disjoint qualification fold provide a public recipe only. No gradient or retry on a result.
        for key in dict.fromkeys(key for _, key, _ in available):
            if key in modules or key not in qualification:
                continue
            admit(key, policies[key.family], "adapted")
        skills.commit_sources(position, by_family)
        for scenario in plan[slot]["evaluation"]:
            game_path(protocol, scenario["game"], "development", scenario["sha256"])
            adapter = open_public(protocol, ledger, scenario["game"], "development", "reuse")
            try:
                outcome, steps, diagnostic = reuse_episode(adapter, f"v4:{slot}", known, arm, modules, models, noise=noise)
                ledger.events.append(dict(event="score", episode=adapter._episode, slot=slot, outcome=outcome, steps=steps))
            finally:
                adapter.close()
            evaluations.append(dict(slot=slot, floor=scenario["floor"], prior_subset=scenario["prior_subset"],
                                    known=sorted(known), outcome=outcome, steps=steps, diagnostic=diagnostic))
        snapshots.append(dict(slot=slot, known=sorted(known), arm_cursor=len(arm_events),
                              modules={key.label: value.digest for key, value in modules.items()}))
    totals = check_ledger(ledger)
    if sum(row["steps"] for row in evaluations) != totals["steps"]["reuse"] or len(evaluations) != 24:
        raise RuntimeError("evaluation audit does not bind exactly 24 native episodes")
    result = dict(method=method, evaluation=evaluations, admissions=admissions, registered=sorted(key.label for key in modules),
                  native=totals, common_preparation=common, training_diagnostics=dict(policy_results),
                  updates=skills.optimizer_steps, wall_clock_seconds=monotonic() - started)
    if runtime is not None:
        result.update(snapshots=snapshots, modules=registry, arm_events=arm_events, journal=ledger.events)
    if zero_shot:
        if sum(qualification_costs.values()) != totals["steps"]["qualification"]:
            raise RuntimeError("qualification costs do not reconcile with the native ledger")
        result.update(qualification_costs=dict(qualification_costs), skipped_training_cases=skipped_training)
    (scratch / "result.json").write_bytes(encoded(result))
    return result


def gate_summary(arms, thresholds, elapsed):
    result = {row["method"]: row for row in arms}
    overall = {arm: sum(case["outcome"] == "success" for case in row["evaluation"]) for arm, row in result.items()}
    prior = {arm: sum(case["outcome"] == "success" and case["prior_subset"] for case in row["evaluation"]) for arm, row in result.items()}
    full = result["Full"]
    checks = dict(capability=all(any(f"/{predicate}/" in label for label in full["registered"]) for predicate in ("In", "Toggled")),
                  full_success=overall["Full"] >= thresholds["full_min_success"],
                  full_margin=all(overall["Full"] - overall[other] >= thresholds["min_paired_margin"] for other in
                                  ("K-only", "S-only", "Unverified-Rule-Update")),
                  prior_margin=all(prior[learner] - prior[other] >= thresholds["min_paired_margin"] for learner in ("Full", "K-only")
                                   for other in ("Static", "S-only")),
                  unavailable=sum(case["outcome"] == "unavailable" for case in full["evaluation"]) <= thresholds["full_max_unavailable"],
                  ledger_and_roles=True, wall_time=elapsed <= thresholds["deadline_seconds"])
    if "required_coverage" in thresholds:
        del checks["full_margin"]
        observed = {(row["contract"]["operation"], row["contract"]["output"],
                     ("lamp" if row["contract"]["operation"] == "use" else
                      {"heat": "microwave", "cool": "fridge", "clean": "sink/sinkbasin"}.get(
                          row["contract"]["operation"], row["contract"]["scope"]))) for row in full["admissions"]
                    if row["registered"] and row["outcomes"] == ["success"] * 3 and len(set(row["floors"])) == 3}
        checks["all_contracts_three_floors"] = set(map(tuple, thresholds["required_coverage"])) <= observed
        checks["zero_negative_transfer"] = overall["Full"] >= overall["K-only"] and overall["S-only"] >= overall["Static"]
    return dict(gates=checks, passed=all(checks.values()), overall_success=overall, prior_subset_success=prior)


def development(output, workers, *, probe=None, arm_runner=run_arm):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not 1 <= workers <= 32:
        raise PermissionError("development acceptance requires hidden GPUs and bounded CPU workers")
    started = monotonic()
    pins = json.loads(CONFIG.read_bytes())
    gate = {**pins["development_gate"], **(probe or {}).get("budget", {})}
    parent, _ = stage1_binding(pins["parent_binding"], pins["parent_binding_sha256"], pins["parent_freeze_sha256"])
    if parent["matrix"] != pins["matrix"] or set(pins["methods"]) != set(METHODS):
        raise PermissionError("protocol changed the comparators or matrix")
    protocol, plan = plan_development(parent["protocol"], gate)
    if probe is not None:
        baseline = ROOT / "tmp/alfworld-v4-round2-diagnostic/round2/plan.json"
        if digest(baseline) != probe["paired_plan_sha256"]:
            raise PermissionError("Round 2 comparison plan changed")
        original = json.loads(baseline.read_bytes())
        for slot, rows in plan.items():
            if (rows["evaluation"] != original[slot]["evaluation"]
                    or rows["qualification"] != original[slot]["qualification"]
                    or rows["training"] != original[slot]["training"][:gate["train_per_slot"]]):
                raise PermissionError("changed paired evaluation, qualification, or training selection")
    output.mkdir(parents=True, exist_ok=False)
    (output / "plan.json").write_bytes(encoded(plan))
    if probe is not None:
        (output / "probe_protocol.json").write_bytes(encoded(probe))
    inherited = {}
    seal = ROOT / "checkpoints/alfworld-kecrl-v1/v38-supervision/stage1-seal.json"
    seal_bytes = seal.read_bytes()
    if sha256(seal_bytes).hexdigest() != pins["stage1_seal_sha256"]:
        raise PermissionError("independent Stage 1 index pin mismatch")
    audit_index = json.loads(seal_bytes)
    for method in gate["methods"]:
        cell = f"{method}:{gate['seed']}:default:0:trivalent"
        path = run_directory(cell) / "training-seal.json"
        if digest(path) != audit_index["runs"][cell]["sha256"]:
            raise PermissionError("sealed acquisition history changed")
        journal = json.loads(path.read_bytes())
        inherited[method] = [sorted(knowledge_at(parent["protocol"], journal, cursor, pins["parent_binding_sha256"])[0])
                             for cursor in range(12)]
    jobs = []
    for slot, roles in plan.items():
        for role, channel in (("development", "training"), ("qualification", "qualification")):
            for scenario in roles[channel]:
                jobs.append((protocol, scenario, role, output / f"prep-{len(jobs):02d}"))
    prep_started = monotonic()
    context = multiprocessing.get_context("spawn")
    with context.Pool(workers, maxtasksperchild=1) as pool:
        harvests = pool.map(harvest, jobs, chunksize=1)
    prep_elapsed = monotonic() - prep_started
    cached = {game: examples for game, examples, _ in harvests}
    training = {slot: [example for row in roles["training"] for example in cached[row["game"]]] for slot, roles in plan.items()}
    qualification = defaultdict(list)
    for roles in plan.values():
        for row in roles["qualification"]:
            for example, key, _ in cached[row["game"]]:
                qualification[key].append(example)
    common = dict(total=sum(row["total"] for _, _, row in harvests), steps={
        key: sum(row["steps"][key] for _, _, row in harvests) for key in COUNTERS})
    coverage = {key.label: sorted({example.floor for example in cases}) for key, cases in qualification.items()}
    (output / "coverage.json").write_bytes(encoded(dict(qualification=coverage, common=common)))
    print(json.dumps(dict(prep_seconds=prep_elapsed, common=common, qualification_floor_support=coverage)), flush=True)
    with context.Pool(min(len(gate["methods"]), workers), maxtasksperchild=1) as pool:
        args = [(method, protocol, plan, training, dict(qualification), inherited[method], pins, gate,
                 output / method, common) for method in gate["methods"]]
        results = pool.map(arm_runner, args, chunksize=1)
    elapsed = monotonic() - started
    receipt = dict(config_sha256=digest(CONFIG), plan_sha256=digest(output / "plan.json"),
                   elapsed_seconds=elapsed, prep_seconds=prep_elapsed, arms=results,
                   prior_subset=sum(row["prior_subset"] for slot in plan.values() for row in slot["evaluation"]),
                   **gate_summary(results, gate, elapsed))
    if probe is not None:
        receipt.update(probe=probe["mode"], probe_protocol_sha256=digest(output / "probe_protocol.json"))
    (output / "gate.json").write_bytes(encoded(receipt))
    print(json.dumps({key: value for key, value in receipt.items() if key != "arms"}), flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", required=True, action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    destination = local_path(args.output, (Path("tmp"), Path("results/alfworld-kecrl-v1")))
    result = development(destination, args.workers)
    raise SystemExit(0 if result["passed"] else 2)
