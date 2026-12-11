"""Stage 1 online scheduling and fail-closed qualified execution."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from experiments.alfworld_kecrl_baselines_v1 import CausalHRL, METHODS
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint, durable_write
from experiments.alfworld_kecrl_v3_engine import checkpoint_state, restore_state
from experiments.alfworld_kecrl_v3_production import (
    CHECKPOINTS, GPU1, PROBE_SCOPES, Controller, Rollouts, _compatible, audit_training as audit_v35, cells,
    game_path, local_path, make_banks, online, probes, qualify, replay_arm, validate_slots,
)
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v36_custody import gpu_node, isolate, require_unreleased, run_directory, stage1_binding
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger, PublicDetector, Truth
from src.environments.alfworld_kecrl_adapter_v3 import encoded, episode_factory


def frozen_episode(adapter, key, budget, planner, arm, modules, device):
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy

    state = adapter.reset(key)
    if not modules:
        return "unavailable", []
    reference = PublicDetector()
    reference.reset(key)
    clean = reference.observe(state.text)
    obs = state.detector_only()
    controller = Controller(obs, planner, arm)
    loaded, used = {}, set()
    ranking = sorted(modules.values(), key=lambda row: (int(row["module"].split(":")[-3]), row["module"]), reverse=True)
    for _ in range(budget):
        choice = controller.choose(obs)
        if choice is None:
            return "unavailable", sorted(used)
        entry = next((record for record in ranking if _compatible(record, choice)), None)
        if entry is None:
            return "unavailable", sorted(used)
        if not clean.permits((*choice.start, *choice.hold)):
            return "failure", sorted(used)
        module = entry["module"]
        if module not in loaded:
            path = local_path(entry["artifact"], (CHECKPOINTS,))
            if path.stat().st_mode & 0o222:
                raise PermissionError("qualified weights are not read-only")
            raw = path.read_bytes()
            if sha256(raw).hexdigest() != entry["sha256"]:
                raise PermissionError("frozen policy digest mismatch")
            loaded[module] = CommandPolicy.from_frozen(raw, device).eval().requires_grad_(False)
        actions, index = loaded[module].act(obs, choice.target, choice.family)
        command = actions[index]
        result = adapter.step(command)
        used.add(module)
        clean = reference.observe(result.observation.text, command)
        actual = [clean.detect(atom).value for atom, _ in choice.hold]
        expected = [value.value for _, value in choice.hold]
        target = clean.detect(choice.target)
        adapter._ledger.events[-1]["qualified_execution"] = dict(module=module, actual_hold=actual, expected_hold=expected,
                                                                 target=target.value)
        if not clean.permits(choice.hold):
            return "failure", sorted(used)
        if result.terminated or result.truncated:
            outcome = "success" if result.reward == 1 and result.terminated and target is Truth.TRUE else "failure"
            return outcome, sorted(used)
        obs = result.observation.detector_only()
    return "failure", sorted(used)


def audited_reuse_events(events, *, modules=None):
    """Project native rewards onto qualification/hold-verified successes for legacy aggregation."""
    allowed = dict(modules or {})
    reuse, used, blocked = set(), {}, set()
    view = []
    for index, event in enumerate(events):
        kind = event["event"]
        if kind == "module":
            allowed[event["module"]] = event
        elif kind == "reset" and event["kind"] == "reuse":
            reuse.add(index)
            used[index] = set()
        elif kind == "step" and event["episode"] in reuse:
            episode = event["episode"]
            receipt = event.get("qualified_execution")
            if not receipt or episode in blocked or receipt["module"] not in allowed:
                raise PermissionError("reuse action is not backed by a qualified Module")
            used[episode].add(receipt["module"])
            actual, expected = receipt["actual_hold"], receipt["expected_hold"]
            hold = allowed[receipt["module"]]["contract"]["hold_capabilities"]
            if (len(actual) != len(hold) or len(expected) != len(hold)
                    or any(value is not None and type(value) is not bool for value in [*actual, receipt["target"]])
                    or any(type(value) is not bool for value in expected)
                    or sorted(expected) != sorted(item.get("value", True) for item in hold)):
                raise PermissionError("incomplete public hold receipt")
            if any(observed is not required for observed, required in zip(actual, expected, strict=True)):
                blocked.add(episode)
            passed = episode not in blocked and event["terminated"] and receipt["target"] is True
            event = {**event, "reward": int(event["reward"] == 1 and passed)}
        elif kind == "score":
            episode = event["episode"]
            if (episode not in used or used[episode] != set(event["modules"])
                    or event["outcome"] not in {"success", "failure", "unavailable"}
                    or (episode in blocked and event["outcome"] != "failure")):
                raise PermissionError("reuse score differs from its qualified execution")
        view.append(event)
    return view


def audit_training(run, protocol, slots):
    return audit_v35({**run, "events": audited_reuse_events(run["events"])}, protocol, slots)


def checkpoint_binding(cell, binding_sha, freeze_sha, workers):
    return dict(cell=cell, binding=binding_sha, freeze=freeze_sha, workers=workers, device="cuda:0", mode="formal")


def train(config, manifest, cell, binding_sha, freeze_sha, device, workers, directory, stop_after):
    import torch
    from experiments.alfworld_kecrl_skills_v1 import SkillEvolution

    method, seed_text, order, rate, detector = cell.split(":")
    seed, fp_rate = int(seed_text), float(rate)
    protocol = config["protocol"]
    slots = manifest["runs"][cell]
    schedule = validate_slots(protocol, slots, order, False)
    caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}
    ledger = InteractionLedger(protocol["budget"]["max_steps_per_run"])
    torch.manual_seed(seed)
    skills = SkillEvolution(device, evolve=METHODS[method][1])
    checkpoint = SlotCheckpoint(directory, checkpoint_binding(cell, binding_sha, freeze_sha, workers))
    state = checkpoint.restore()
    modules, arm_events, snapshots, telemetry, consumed, knowledge_snapshots = {}, [], [], [], set(), []
    start, elapsed = 0, 0.
    if state:
        restore_state(state, skills, ledger)
        modules, arm_events, snapshots, telemetry = (state[field] for field in ("modules", "arm_events", "snapshots", "probes"))
        consumed = set(state["probe_games"])
        knowledge_snapshots = state["knowledge_snapshots"]
        start, elapsed = state["slots"], state["seconds"]
    banks = make_banks(protocol, METHODS[method][0], binding_sha, state["banks"] if state else None)
    arm = replay_arm(method, arm_events)
    planner = BackwardPlanner(banks, binary=detector == "closed_world",
                              alternative_open_rule=arm.absent_parent_witness if isinstance(arm, CausalHRL) else None)
    split, root = split_for(protocol), protocol["corpus"]["root"]
    clean = episode_factory(split, root, ledger, roles={"qualification", "knowledge_acquisition"}, limit=60)
    noisy = episode_factory(split, root, ledger, roles={"development"}, limit=60, rate=fp_rate, seed=seed)
    tasks = {task["id"]: task for task in protocol["tasks"]}
    end = stop_after if stop_after is not None else len(schedule)
    if not start <= end <= len(schedule):
        raise PermissionError("cannot roll back the committed slot cursor")
    with Rollouts(protocol, workers, fp_rate, seed) as rollouts:
        for position in range(start, end):
            task, began = schedule[position], monotonic()
            slot = slots[task]
            checkpoint.start(position, caps)
            with ledger.position(caps):
                ledger.events.append(dict(event="position", position=position, task=task))
                arm.begin_task()
                arm_events.append(dict(op="begin"))
                for row in slot["training"]:
                    game_path(protocol, row["game"], "development", row["sha256"])
                models = {}
                experience = online(rollouts, ledger, slot["training"], position, planner, arm, models, skills, arm_events,
                                    protocol["budget"]["max_episode_steps"])
                probes(protocol, clean, ledger, slot["probe"], planner, arm, PROBE_SCOPES.get(tasks[task]["family"]),
                       telemetry, arm_events, consumed=consumed)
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
            elapsed += monotonic() - began
            state = checkpoint_state(skills, ledger, modules, position + 1, elapsed)
            knowledge_snapshots.append({scope: bank.evolution.to_dict() for scope, bank in banks.items()})
            state.update(arm_events=arm_events, snapshots=snapshots, probes=telemetry, probe_games=sorted(consumed),
                         banks=knowledge_snapshots[-1], knowledge_snapshots=knowledge_snapshots)
            checkpoint.seal(state)
    result = dict(mode="formal", caps=caps, cell=cell, method=method, seed=seed, order=order, fp_rate=fp_rate, detector=detector,
                  binding_sha256=binding_sha, freeze_sha256=freeze_sha, sealed=end == len(schedule),
                  snapshots=snapshots, events=ledger.events, ledger=ledger.snapshot(), arm_events=arm_events,
                  probes=telemetry, seconds=elapsed, updates=skills.optimizer_steps,
                  bank_status={scope: bank.evolution.to_dict() for scope, bank in banks.items()},
                  knowledge_snapshots=knowledge_snapshots)
    result["audit"] = audit_training(result, protocol, slots)
    if result["sealed"]:
        path = directory / "training-seal.json"
        durable_write(path, encoded(result), exclusive=True)
        path.chmod(0o444)
    return result


if __name__ == "__main__":
    from experiments.alfworld_kecrl_skills_v1 import compute_device
    from experiments.alfworld_kecrl_v3_supervisor import require_supervisor
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding")
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--stop-after", type=int, choices=range(1, 13))
    args = parser.parse_args()
    require_supervisor(args.workers)
    config, binding = stage1_binding(args.binding, args.binding_sha, args.freeze_sha)
    if args.cell not in cells(config):
        raise PermissionError("unauthorized Stage 1 cell")
    require_unreleased()
    directory = local_path(run_directory(args.cell), (CHECKPOINTS,))
    scratch = directory / "scratch"
    scratch.mkdir(exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch), CUDA_CACHE_PATH=str(scratch))
    node = gpu_node()
    torch.set_num_threads(1)
    device = compute_device("gpu1")
    torch.empty(0, device=device)
    isolate("train", directory, scratch, gpu=node)
    result = train(config, binding, args.cell, args.binding_sha, args.freeze_sha, device,
                   args.workers, directory, args.stop_after)
    print(json.dumps(result["audit"], ensure_ascii=False))
