"""v3.7 Stage 1; reuse v3.6 execution gates with a scoped surface evidence arm."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

from experiments.alfworld_kecrl_baselines_v1 import CausalHRL, METHODS
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner, category
from experiments.alfworld_kecrl_v1_evaluator import digest
from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint, durable_write
from experiments.alfworld_kecrl_v3_engine import checkpoint_state, restore_state
from experiments.alfworld_kecrl_v3_production import (
    CHECKPOINTS, PROBE_SCOPES, Rollouts, _compatible, cells, game_path, local_path, make_banks,
    online, probes, qualify, replay_arm, validate_slots,
)
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v36_custody import gpu_node
from experiments.alfworld_kecrl_v36_production import audit_training as audit_v36, checkpoint_binding, frozen_episode as frozen_v36
from experiments.alfworld_kecrl_v37_custody import isolate, require_unreleased, run_directory, stage1_binding, stripped_slots
from experiments.alfworld_kecrl_v37_surface import SURFACES, SurfaceKnowledge, cost_bound
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger
from src.environments.alfworld_kecrl_adapter_v3 import encoded, episode_factory
from src.environments.alfworld_kecrl_adapter_v37 import clean_episode_factory


class QualifiedProposer:
    def __init__(self, arm, modules):
        self.arm, self.modules = arm, tuple(modules.values())

    def proposal(self, options, obs):
        return self.arm.proposal([option for option in options if any(_compatible(record, option) for record in self.modules)], obs)


def frozen_episode(adapter, key, budget, planner, arm, modules, device):
    return frozen_v36(adapter, key, budget, planner, QualifiedProposer(arm, modules), modules, device)


def surface_banks(protocol, method, binding_sha, state=None):
    return {kind: SurfaceKnowledge(protocol, kind, binding_sha, digest(Path(__file__)),
                                   None if state is None else state[kind])
            for kind in SURFACES} if METHODS[method][0] or method == "Causal HRL" else {}


def refresh(planner, surfaces):
    planner.surfaces = frozenset(set(SURFACES) - {kind for kind, bank in surfaces.items() if bank.released()})


def surface_probes(protocol, opening, ledger, task, rows, surfaces, telemetry):
    for row in rows:
        bank = surfaces.get(category(row["surface"]))
        if bank is None or ledger.remaining("probe") < cost_bound(row):
            continue
        game_path(protocol, row["game"], "knowledge_acquisition", row["sha256"])
        result = bank.run(protocol, opening, ledger, row)
        telemetry.append({**result, "scope": bank.scope["receptacle_class"], "kind": "fixed_surface",
                          "task": task, "game": row["game"]})


def audit_training(run, protocol, slots):
    return audit_v36(run, protocol, stripped_slots(slots, merge=True))


def train(config, manifest, cell, binding_sha, freeze_sha, device, workers, directory, stop_after):
    import torch
    from experiments.alfworld_kecrl_skills_v1 import SkillEvolution

    method, seed_text, order, rate, detector = cell.split(":")
    seed, fp_rate = int(seed_text), float(rate)
    protocol, slots = config["protocol"], manifest["runs"][cell]
    schedule = validate_slots(protocol, stripped_slots(slots, merge=True), order, False)
    caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}
    ledger = InteractionLedger(protocol["budget"]["max_steps_per_run"])
    torch.manual_seed(seed)
    skills = SkillEvolution(device, evolve=METHODS[method][1])
    checkpoint = SlotCheckpoint(directory, checkpoint_binding(cell, binding_sha, freeze_sha, workers))
    state = checkpoint.restore()
    modules, arm_events, snapshots, telemetry, consumed, knowledge_views, surface_views = {}, [], [], [], set(), [], []
    start, elapsed = 0, 0.
    if state:
        restore_state(state, skills, ledger)
        modules, arm_events, snapshots, telemetry = (state[field] for field in ("modules", "arm_events", "snapshots", "probes"))
        consumed = set(state["probe_games"])
        knowledge_views, surface_views = state["knowledge_snapshots"], state["surface_snapshots"]
        start, elapsed = state["slots"], state["seconds"]
    banks = make_banks(protocol, METHODS[method][0], binding_sha, state["banks"] if state else None)
    surfaces = surface_banks(protocol, method, binding_sha, surface_views[-1] if surface_views else None)
    arm = replay_arm(method, arm_events)
    planner = BackwardPlanner(banks, binary=detector == "closed_world",
                              alternative_open_rule=arm.absent_parent_witness if isinstance(arm, CausalHRL) else None)
    refresh(planner, surfaces)
    split, root = split_for(protocol), protocol["corpus"]["root"]
    clean = clean_episode_factory(split, root, ledger, roles={"qualification", "knowledge_acquisition"}, limit=60)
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
                surface_probes(protocol, clean, ledger, task, slot["surface_probe"], surfaces, telemetry)
                refresh(planner, surfaces)
                for family, cases in sorted(slot["qualification"].items()):
                    if family in models and ledger.remaining("qualification") >= 180:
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
            knowledge_views.append({scope: bank.evolution.to_dict() for scope, bank in banks.items()})
            surface_views.append({scope: bank.evolution.to_dict() for scope, bank in surfaces.items()})
            state = checkpoint_state(skills, ledger, modules, position + 1, elapsed)
            state.update(arm_events=arm_events, snapshots=snapshots, probes=telemetry, probe_games=sorted(consumed),
                         banks=knowledge_views[-1], knowledge_snapshots=knowledge_views, surface_snapshots=surface_views)
            checkpoint.seal(state)
    result = dict(mode="formal", caps=caps, cell=cell, method=method, seed=seed, order=order, fp_rate=fp_rate, detector=detector,
                  binding_sha256=binding_sha, freeze_sha256=freeze_sha, sealed=end == len(schedule),
                  snapshots=snapshots, events=ledger.events, ledger=ledger.snapshot(), arm_events=arm_events,
                  probes=telemetry, seconds=elapsed, updates=skills.optimizer_steps,
                  bank_status={scope: bank.evolution.to_dict() for scope, bank in banks.items()},
                  knowledge_snapshots=knowledge_views, surface_snapshots=surface_views)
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
    scratch = local_path(directory / "scratch", (CHECKPOINTS,))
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
