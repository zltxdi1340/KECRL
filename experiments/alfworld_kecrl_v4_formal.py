"""CPU-only ALFWorld v4 scientific payloads shared by development and production."""

from base64 import b64decode
from collections import Counter, defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

from experiments.alfworld_kecrl_baselines_v1 import METHODS
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_skills_v1 import Decision
from experiments.alfworld_kecrl_v1_evaluator import summarize
from experiments.alfworld_kecrl_v3_production import (
    PROBE_SCOPES, as_observation, local_path, make_banks, observation_json, replay_arm,
)
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v37_production import surface_banks
from experiments.alfworld_kecrl_v4_control import QualifiedModule, Request, SkillKey
from experiments.alfworld_kecrl_v4_driver import (
    BoundPolicy, Example, acquire_world, check_ledger, harvest_scene, reuse_episode, run_arm, sandbox,
)
from src.environments.alfworld_kecrl_adapter_v1 import (
    COUNTERS, InteractionLedger, official_textworld, ALFWorldAdapter,
)
from src.environments.alfworld_kecrl_adapter_v3 import INSTALL, cache_identity, episode_factory


def decode_key(value):
    return SkillKey(value["operation"], value["output"], value["scope"], tuple(value["parameter_types"]),
                    tuple(map(tuple, value["start"])), tuple(map(tuple, value["hold"])))


def encode_example(example, key, record):
    return dict(example=asdict(example), key=asdict(key), observation=observation_json(record.observation),
                actions=list(record.actions), chosen=record.chosen)


def decode_example(row):
    case = Example(**{**row["example"], "prefix": tuple(row["example"]["prefix"])})
    key = decode_key(row["key"])
    req = Request(key, case.r, case.obj, case.lamp)
    actions, chosen = tuple(row["actions"]), row["chosen"]
    if len(actions) < 2 or actions[chosen] != req.command:
        raise PermissionError("public preparation has invalid bound action")
    return case, key, Decision(as_observation(row["observation"]), req, key.family, actions, chosen, 1., True)


def prepare_row(protocol, row, role):
    game, examples, ledger = harvest_scene(protocol, row, role)
    return dict(game=game, role=role, ledger=ledger, examples=[encode_example(*entry) for entry in examples])


def prepared_inputs(plan, records):
    by_game = {row["game"]: row for row in records}
    expected = {row["game"]: role for slot in plan.values()
                for field, role in (("training", "development"), ("qualification", "qualification"))
                for row in slot[field]}
    if len(by_game) != len(records) or {game: row["role"] for game, row in by_game.items()} != expected:
        raise PermissionError("preparation barrier has wrong scene roles or coverage")
    decoded = {game: [decode_example(entry) for entry in row["examples"]] for game, row in by_game.items()}
    training = {slot: [entry for row in roles["training"] for entry in decoded[row["game"]]] for slot, roles in plan.items()}
    qualification = defaultdict(list)
    for roles in plan.values():
        for row in roles["qualification"]:
            for case, key, _ in decoded[row["game"]]:
                qualification[key].append(case)
    steps = dict.fromkeys(COUNTERS, 0)
    resets = Counter()
    for row in records:
        tally = row["ledger"]
        channel = "training" if row["role"] == "development" else "qualification"
        if tally["total"] != tally["steps"][channel] or tally["total"] != sum(tally["steps"].values()):
            raise PermissionError("preparation ledger contains a cross-channel interaction")
        steps[channel] += tally["total"]
        resets.update(tally["resets"])
    return training, dict(qualification), dict(total=sum(steps.values()), steps=steps, resets=dict(resets))


def signed_acquisition(protocol, acquisition, binding_sha, method, ledger_sink):
    banks = make_banks(protocol, METHODS[method][0], binding_sha)
    surfaces = surface_banks(protocol, method, binding_sha)
    planner = BackwardPlanner(banks)
    task_specs = {task["id"]: task for task in protocol["tasks"]}
    consumed = set()
    def acquire(task, arm, ledger, events):
        start = len(ledger_sink)
        def opening(game, role, kind):
            root = Path(protocol["corpus"]["root"])
            cache = INSTALL / "cache/sas-v2" / f"{cache_identity((root / game).read_bytes())}.json"
            factory = episode_factory(split_for(protocol), root, ledger, roles={"knowledge_acquisition"},
                                      limit=60, cache="disk" if cache.is_file() else "memory")
            return factory(game, role, kind)
        with ledger.position(protocol["budget"]["per_position"]):
            acquire_world(protocol, opening, ledger, task, acquisition[task], planner, arm,
                          PROBE_SCOPES.get(task_specs[task]["family"]), ledger_sink, events, surfaces, consumed)
        known = {scope for scope, bank in banks.items()
                 if "open_guard_removed" in bank.evolution.confirmed_mechanism_ids()}
        known.update(scope for scope, bank in surfaces.items() if bank.released())
        if method == "Causal HRL":
            known.update(scope for scope in ("microwave", "fridge") if arm.absent_parent_witness(scope))
        for entry in ledger_sink[start:]:
            entry.setdefault("slot", task)
        return frozenset(known)
    return acquire, banks, surfaces


def train_payload(pins, protocol, prepared, acquisition, cell, binding_sha, scratch):
    method, seed, order, rate, detector = cell.split(":")
    gate = {**pins["development_gate"], "seed": int(seed)}
    telemetry = []
    training, qualification, common = prepared_inputs(prepared["plan"], prepared["records"])
    sandbox(scratch)
    acquire, banks, surfaces = signed_acquisition(protocol, acquisition, binding_sha, method, telemetry)
    noise = (float(rate), int(seed), detector == "closed_world") if float(rate) or detector == "closed_world" else None
    result = run_arm((method, protocol, prepared["plan"], training, qualification, [], pins, gate, scratch, common),
                     runtime=dict(order=order, noise=noise, acquire=acquire))
    elapsed = result.pop("wall_clock_seconds")
    result.update(cell=cell, order=order, seed=int(seed), fp_rate=float(rate), detector=detector, probes=telemetry,
                  bank_status={scope: bank.evolution.to_dict() for scope, bank in banks.items()},
                  surface_status={scope: bank.evolution.to_dict() for scope, bank in surfaces.items()})
    audit_payload(result, pins, protocol, prepared["plan"], acquisition)
    return result, elapsed


def validate_modules(run):
    successful = {}
    for row in run["admissions"]:
        key = decode_key(row["contract"])
        if row["key"] != key.label or len(set(row["floors"])) != 3 or len(set(row["games"])) != 3:
            raise PermissionError("invalid typed qualification receipt")
        if row["registered"]:
            if key.label in successful or row["outcomes"].count("success") < 2 or "unknown" in row["outcomes"]:
                raise PermissionError("invalid or overwritten qualified Module")
            successful[key.label] = row
    if set(successful) != set(run["modules"]):
        raise PermissionError("Module registry differs from independent qualifications")
    observed = {}
    for label, entry in run["modules"].items():
        key = decode_key(entry["contract"])
        weights = b64decode(entry["weights"], validate=True)
        if (key.label != label or entry["contract"] != successful[label]["contract"]
                or entry["floors"] != successful[label]["floors"] or not weights
                or sha256(weights).hexdigest() != entry["weight_sha256"]
                or entry["weight_sha256"] != successful[label]["weight_sha256"]):
            raise PermissionError("frozen Module SHA or SkillKey changed")
        observed[label] = QualifiedModule(key, weights, entry["weight_sha256"], tuple(entry["floors"]))
    prior = {}
    for view in run["snapshots"]:
        expected = {label: module.digest for label, module in observed.items()
                    if successful[label]["slot"] == view["slot"]}
        prior.update(expected)
        if prior != view["modules"]:
            raise PermissionError("non-monotonic Module registry at snapshot")
    return observed


def audit_payload(run, pins, protocol, plan, acquisition):
    validate_modules(run)
    if [row["slot"] for row in run["snapshots"]] != protocol["orders"][run["order"]]:
        raise PermissionError("snapshot order does not match its independent curriculum")
    allowed = defaultdict(set)
    qualification_floors = {}
    for task, roles in plan.items():
        for field, role, kind in (("training", "development", "training"), ("qualification", "qualification", "qualification"),
                                  ("evaluation", "development", "reuse")):
            allowed[(role, kind)].update(row["game"] for row in roles[field])
        qualification_floors.update((row["game"], row["floor"]) for row in roles["qualification"])
        allowed[("knowledge_acquisition", "probe")].update(row["game"] for field in ("probe", "surface_probe")
                                                        for row in acquisition[task][field])
    if len(set.union(*allowed.values())) != sum(map(len, allowed.values())):
        raise PermissionError("a native scene was paired across interaction roles")
    if any([qualification_floors.get(game) for game in row["games"]] != row["floors"] for row in run["admissions"]):
        raise PermissionError("a qualification receipt does not bind its three eligible floors")
    by_episode, failed, executions, scored = {}, set(), defaultdict(list), []
    snapshots = {view["slot"]: view["modules"] for view in run["snapshots"]}
    steps, resets = Counter(), Counter()
    for i, row in enumerate(run["journal"]):
        if row["event"] == "reset":
            kind = row["role"], row["kind"]
            if row["game"] not in allowed[kind]:
                raise PermissionError("native scene escaped its signed role")
            resets[row["role"]] += 1
            by_episode[i] = row
        elif row["event"] == "step":
            ep = by_episode[row["episode"]]
            steps[ep["kind"]] += 1
            if ep["kind"] == "reuse":
                receipt = row.get("v4_execution")
                slot = ep["key"].split(":")[1]
                if (not receipt or not receipt["pre_verified"] or receipt["contract"] not in snapshots[slot]
                        or row["episode"] in failed or len(receipt["hold"]) != len(receipt["actual_hold"])):
                    raise PermissionError("reuse step bypassed a frozen Module or clean hold")
                executions[row["episode"]].append(receipt)
                if receipt["actual_hold"] != receipt["expected_hold"]:
                    failed.add(row["episode"])
        elif row["event"] == "score":
            episode, outcome = row["episode"], row["outcome"]
            receipt = executions[episode][-1] if executions[episode] else {}
            if (by_episode[episode]["kind"] != "reuse" or row["steps"] != len(executions[episode])
                    or outcome == "success" and (episode in failed or receipt.get("terminated") is not True
                                                 or receipt.get("reward") != 1 or receipt.get("target") is not True)
                    or episode in failed and outcome != "failure"):
                raise PermissionError("native result does not match its guarded action journal")
            scored.append((row["slot"], outcome, row["steps"]))
    tally = run["native"]
    if (dict(steps) != {k: v for k, v in tally["steps"].items() if v}
            or dict(resets) != {k: v for k, v in tally["resets"].items() if v}
            or sum(steps.values()) != tally["total"]
            or scored != [(row["slot"], row["outcome"], row["steps"]) for row in run["evaluation"]]
            or tally["total"] + run["common_preparation"]["total"] > pins["max_steps_per_cell"] - pins["final_reserved_reuse"]
            or any(row["outcomes"].count("success") > 3 for row in run["admissions"])):
        raise PermissionError("Stage 1 interactions do not fit their budget or roles")


def score_payload(run, protocol, manifest, ledger=None, opening=None):
    registry = validate_modules(run)
    ledger = InteractionLedger(7200) if ledger is None else ledger
    if opening is None:
        def opening(row, ledger):
            root = Path(protocol["corpus"]["root"])
            split_for(protocol).validate(row["game"], "final_test")
            path = local_path(root / row["game"], (root / Path(row["game"]).parts[0],))
            if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise PermissionError("terminal payload SHA changed")
            return ALFWorldAdapter(official_textworld(path), ledger, role="final_test", kind="reuse",
                                   episode_limit=60, game=row["game"])
    models = {module.digest: BoundPolicy.from_frozen(module.weights, torch.device("cpu")).eval().requires_grad_(False)
              for module in registry.values()}
    views = {row["slot"]: row for row in run["snapshots"]}
    noise = (run["fp_rate"], run["seed"], run["detector"] == "closed_world")
    noise = None if not noise[0] and not noise[2] else noise
    scores = []
    with torch.inference_mode():
        for task, cases in manifest.items():
            for phase in ("online", "final"):
                view = views[task] if phase == "online" else run["snapshots"][-1]
                arm = replay_arm(run["method"], run["arm_events"][:view["arm_cursor"]])
                active = {registry[label].key: registry[label] for label in view["modules"]}
                for i, row in enumerate(cases):
                    adapter = opening(row, ledger)
                    try:
                        outcome, steps, diagnostic = reuse_episode(adapter, f"{task}:{i}", view["known"], arm,
                                                                    active, models, noise=noise)
                        ledger.events.append(dict(event="score", episode=adapter._episode, task=task, case=i,
                                                  phase=phase, outcome=outcome, steps=steps))
                    finally:
                        adapter.close()
                    scores.append(dict(task=task, case=i, phase=phase, outcome=outcome, steps=steps, diagnostic=diagnostic))
    final = check_ledger(ledger, final=True)
    if final["total"] != sum(row["steps"] for row in scores) or final["resets"]["final_test"] != len(scores):
        raise PermissionError("terminal journal is not reconciled")
    terminal = {}
    observed = set()
    for i, event in enumerate(ledger.events):
        if event["event"] == "reset":
            terminal[i] = [event["game"], 0, None]
        elif event["event"] == "step":
            entry = terminal[event["episode"]]
            if entry[1] == 60 or (entry[2] and entry[2]["terminated"]):
                raise PermissionError("terminal episode exceeded its native stop")
            entry[1] += 1
            entry[2] = event["v4_execution"]
        elif event["event"] == "score":
            game, cost, last = terminal[event["episode"]]
            task, case, phase = event["task"], event["case"], event["phase"]
            if ((task, case, phase) in observed or game != manifest[task][case]["game"] or cost != event["steps"]
                    or event["outcome"] == "success" and
                    (not last or last["reward"] != 1 or not last["terminated"] or last["target"] is not True
                     or last["expected_hold"] != last["actual_hold"])):
                raise PermissionError("terminal score is not supported by its sealed native journal")
            observed.add((task, case, phase))
    if len(observed) != 2 * sum(map(len, manifest.values())):
        raise PermissionError("terminal manifest was not evaluated exactly once per frozen view")
    combined = {key: run["native"]["steps"][key] + run["common_preparation"]["steps"][key] + final["steps"][key]
                for key in COUNTERS}
    if sum(combined.values()) > 48000:
        raise PermissionError("combined train and score interaction allowance exceeded")
    pairs = {(row["task"], row["case"], row["phase"]): row["outcome"] for row in scores}
    forgotten = sum(outcome == "success" and pairs[task, i, "final"] != "success"
                    for (task, i, phase), outcome in pairs.items() if phase == "online")
    owners = {event["game"]: True for event in run["journal"]
              if event["event"] == "reset" and event["kind"] == "training"}
    metrics = summarize([("final_test", manifest[row["task"]][row["case"]]["game"],
                          row["task"], row["phase"], row["outcome"]) for row in scores],
                        dict(total=sum(combined.values()), steps=combined), owners, registry)
    metrics.update(paired_success_lost=forgotten,
                   final_outcomes=dict(Counter(row["outcome"] for row in scores if row["phase"] == "final")))
    return dict(cell=run["cell"], scores=scores, final_ledger=final, journal=ledger.events,
                metrics=metrics)
