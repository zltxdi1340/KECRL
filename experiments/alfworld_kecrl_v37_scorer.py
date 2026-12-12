"""CPU-only scoring after a later permit binds the complete Stage 1 seal."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

from experiments.alfworld_kecrl_baselines_v1 import CausalHRL
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner, category
from experiments.alfworld_kecrl_v1_evaluator import digest, summarize
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, cells, local_path, pinned_json, replay_arm
from experiments.alfworld_kecrl_v3_scorer import audit_final_journal, validate_final
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v37_custody import BINDINGS, STAGE1_SEAL, isolate, run_directory, stage1_binding, stage2_permit, stripped_slots
from experiments.alfworld_kecrl_v36_production import audited_reuse_events
from experiments.alfworld_kecrl_v36_scorer import inspect_run as inspect_v36
from experiments.alfworld_kecrl_v37_production import frozen_episode, refresh, surface_banks
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, InteractionLedger, official_textworld
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def inspect_run(config, binding, cell, seal, freeze_sha, binding_sha):
    slots, protocol = binding["runs"][cell], config["protocol"]
    compatible = {"runs": {cell: stripped_slots(slots, merge=True)}}
    receipt = inspect_v36(config, compatible, cell, seal, freeze_sha, binding_sha)
    history = seal["surface_snapshots"]
    if len(history) != len(seal["snapshots"]):
        raise PermissionError("surface snapshot count changed")
    allowed = {(task, row["game"], category(row["surface"])) for task, slot in slots.items() for row in slot["surface_probe"]}
    split = split_for(protocol)
    entries = [row for row in seal["probes"] if row.get("kind") == "fixed_surface"]
    keys = [(row["task"], row["game"], row["scope"]) for row in entries]
    if len(set(keys)) != len(keys) or set(keys) - allowed:
        raise PermissionError("surface evidence is missing provenance in the paired custody manifest")
    previous, expected = {}, {}
    for snapshot, state in zip(seal["snapshots"], history, strict=True):
        task = snapshot["task"]
        for row in entries:
            if row["task"] == task:
                scene = str(split.validate(row["game"], "knowledge_acquisition"))
                expected.setdefault(row["scope"], []).append((scene, row["digest"], row["cost"], row["witness"]))
        banks = surface_banks(protocol, seal["method"], binding_sha, state)
        if set(banks) != set(state) or any(state[kind]["operations"][:len(ops)] != ops for kind, ops in previous.items()):
            raise PermissionError("sealed surface scope or operation history changed")
        actual = {}
        for kind, bank in banks.items():
            for entry in bank.evolution.evidence:
                payload = entry["evidence"]
                meta = payload["intervention_metadata"]
                actual.setdefault(kind, []).append((meta["base_world_id"], payload["public_observation"]["pair_digest"],
                                                    meta["cost"], entry["observation"] == 1))
        if expected != actual:
            raise PermissionError("surface receipts do not match the executed probe ledger")
        previous = {kind: value["operations"] for kind, value in state.items()}
    return {**receipt, "surface_sha256": sha256(encoded(history)).hexdigest()}


def verified_inputs(config, binding, cell, freeze_sha, binding_sha, stage1_sha, permit_path, permit_sha):
    reference = stage2_permit(permit_path, permit_sha, freeze_sha, binding_sha, stage1_sha)
    index_path = local_path(STAGE1_SEAL, (CHECKPOINTS,))
    index = pinned_json(index_path, stage1_sha)
    if (set(index) != {"schema", "freeze_sha256", "stage1_binding_sha256", "runs"}
            or index["schema"] != "alfworld-v37-stage1-seal" or index["freeze_sha256"] != freeze_sha
            or index["stage1_binding_sha256"] != binding_sha or set(index["runs"]) != cells(config) or cell not in index["runs"]
            or index_path.stat().st_mode & 0o222):
        raise PermissionError("Stage 1 seal is incomplete, writable, or belongs to a different execution")
    row = index["runs"][cell]
    path = local_path(run_directory(cell) / "training-seal.json", (CHECKPOINTS,))
    if row["path"] != str(path) or path.stat().st_mode & 0o222:
        raise PermissionError("cell journal provenance not sealed")
    seal = pinned_json(path, row["sha256"])
    if {key: value for key, value in row.items() if key not in {"path", "sha256"}} != inspect_run(
            config, binding, cell, seal, freeze_sha, binding_sha):
        raise PermissionError("cell snapshots differ from Stage 1 seal commitments")
    return seal, reference


def score_cell(seal, protocol, manifest, device):
    ledger = InteractionLedger(7200)
    root = Path(protocol["corpus"]["root"])
    snapshots = {view["task"]: view for view in seal["snapshots"]}
    scores = []
    surface_states = {view["task"]: state for view, state in zip(seal["snapshots"], seal["surface_snapshots"], strict=True)}
    for task, rows in manifest[str(seal["seed"])].items():
        for stage in ("online", "final"):
            view = snapshots[task] if stage == "online" else seal["snapshots"][-1]
            arm = replay_arm(seal["method"], seal["arm_events"][:view["arm_events"]])
            banks = {scope: SimpleNamespace(evolution=SimpleNamespace(confirmed_mechanism_ids=lambda ids=tuple(ids): ids))
                     for scope, ids in view["knowledge"].items()}
            planner = BackwardPlanner(banks, binary=seal["detector"] == "closed_world",
                                      alternative_open_rule=arm.absent_parent_witness if isinstance(arm, CausalHRL) else None)
            refresh(planner, surface_banks(protocol, seal["method"], seal["binding_sha256"], surface_states[view["task"]]))
            position_modules = view["modules"]
            for index, row in enumerate(rows):
                game = row["game"]
                path = local_path(root / game, (root / "valid_unseen",))
                if digest(path) != row["sha256"]:
                    raise PermissionError("final payload does not match the released fingerprint")
                adapter = ALFWorldAdapter(official_textworld(path), ledger, role="final_test", kind="reuse",
                                           episode_limit=60, fp_rate=seal["fp_rate"], noise_seed=seal["seed"], game=game)
                try:
                    offset = len(ledger.events)
                    outcome, used = frozen_episode(adapter, f"{task}:{index}", 60, planner, arm, position_modules, device)
                    # Validate the receipt against the particular online/final view, not all later Modules.
                    episode = ledger.events[offset:]
                    rebased = [episode[0], *({**step, "episode": 0} for step in episode[1:])]
                    verified = audited_reuse_events(rebased, modules=position_modules)
                    if (outcome == "success") != (len(verified) > 1 and verified[-1]["reward"] == 1):
                        raise PermissionError("terminal score does not match qualified execution")
                    scores.append(("final_test", game, task, stage, outcome))
                finally:
                    adapter.close()
    final_modules = seal["snapshots"][-1]["modules"]
    projection = SimpleNamespace(events=audited_reuse_events(ledger.events, modules=final_modules),
                                 total=ledger.total, snapshot=ledger.snapshot)
    total = audit_final_journal(seal, projection, manifest[str(seal["seed"])], scores)
    owners = {event["game"]: True for event in seal["events"] if event["event"] == "reset" and event["kind"] == "training"}
    return dict(cell=seal["cell"], metrics=summarize(scores, total, owners, final_modules), ledger=total,
                scores=scores, native_final_journal=ledger.events)


if __name__ == "__main__":
    from experiments.alfworld_kecrl_v3_supervisor import require_lease

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding")
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--stage1-seal-sha", required=True)
    parser.add_argument("--permit", required=True)
    parser.add_argument("--permit-sha", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--scratch", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Stage 2 requires an explicitly CPU-only process")
    require_lease()
    config, binding = stage1_binding(args.binding, args.binding_sha, args.freeze_sha)
    seal, reference = verified_inputs(config, binding, args.cell, args.freeze_sha, args.binding_sha, args.stage1_seal_sha,
                                     args.permit, args.permit_sha)
    scratch = local_path(args.scratch, (STAGE1_SEAL.parent / "scratch",))
    isolate("score", run_directory(args.cell), scratch)
    manifest = pinned_json(local_path(reference["path"], BINDINGS), reference["sha256"])
    validate_final(config["protocol"], manifest)
    import torch

    torch.set_num_threads(1)
    with torch.inference_mode():
        output = score_cell(seal, config["protocol"], manifest, torch.device("cpu"))
    print(json.dumps(output, ensure_ascii=False))
