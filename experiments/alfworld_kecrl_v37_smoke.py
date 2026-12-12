"""Bounded GPU1 development check from prevalidated public recipes."""

import fcntl
import json
import os
from pathlib import Path
import subprocess

from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_v1_evaluator import digest, verify_freeze
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import GPU1, game_path
from experiments.alfworld_kecrl_v3_supervisor import OWNERSHIP
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v36_custody import gpu_node
from experiments.alfworld_kecrl_v37_custody import isolate
from experiments.alfworld_kecrl_v37_production import refresh, surface_banks
from experiments.alfworld_kecrl_v37_stage1_recipes import PARENT, PARENT_SHA, PREPARED, qualify_candidate
from src.environments.alfworld_kecrl_adapter_v1 import Atom, InteractionLedger
from src.environments.alfworld_kecrl_adapter_v3 import encoded
from src.environments.alfworld_kecrl_adapter_v37 import clean_episode_factory


OUTPUT = Path("results/alfworld-kecrl-v1/v37-development-smoke.json")
SCRATCH = Path("checkpoints/alfworld-kecrl-v1/v37-development-smoke")


def smoke():
    import torch
    from experiments.alfworld_kecrl_skills_v1 import CommandPolicy, compute_device

    protocol = verify_freeze(PARENT, PARENT_SHA)["protocol"]
    prepared = json.loads(PREPARED.read_bytes())
    prepared_sha = digest(PREPARED)
    slots = prepared["seeds"][str(protocol["seeds"][0])]
    witness = slots["P0"]["surface_probe"][0]
    qualification = next(row for row in slots["L0"]["qualification"]["NavigateTo"]
                         if split_for(protocol).validate(row["game"], "qualification") >= 200)
    for row, role in ((witness, "knowledge_acquisition"), (qualification, "qualification")):
        game_path(protocol, row["game"], role, row["sha256"])
    result_directory = OUTPUT.parent.absolute()
    scratch = SCRATCH.absolute()
    scratch.mkdir(exist_ok=True)
    node = gpu_node()
    os.environ.update(TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch), CUDA_CACHE_PATH=str(scratch))
    torch.set_num_threads(1)
    torch.manual_seed(0)
    device = compute_device("gpu1")
    torch.cuda.set_per_process_memory_fraction(0.005, device)
    model = CommandPolicy().to(device).eval().requires_grad_(False)
    isolate("train", result_directory, scratch, gpu=node)
    ledger = InteractionLedger(48)
    opening = clean_episode_factory(split_for(protocol), protocol["corpus"]["root"], ledger,
                                    roles={"knowledge_acquisition", "qualification"}, limit=30)
    obj, support = witness["object_id"], witness["surface"]
    adapter = opening(witness["game"], "knowledge_acquisition", "probe")
    try:
        adapter.reset("v37-development-planner")
        for action in (*witness["prefix"], f"go to {support}"):
            feedback = adapter.step(action)
            assert not (feedback.terminated or feedback.truncated)
        view = feedback.observation
    finally:
        adapter.close()
    goal = Atom("In", (obj, support))
    absent, active = BackwardPlanner(), BackwardPlanner()
    assert not absent.chain(goal, view)
    banks = surface_banks(protocol, "Full", prepared_sha)
    pair = banks["countertop"].run(protocol, opening, ledger, witness)
    refresh(active, banks)
    command = f"move {obj} to {support}"
    assert pair["witness"] and active.chain(goal, view) == (command,) and not absent.chain(goal, view)
    assert active.surfaces == {"sidetable"}
    with torch.inference_mode():
        choices, _ = model.act(view, goal, "TransferObject")
    assert command in choices and next(model.parameters()).is_cuda
    assert qualify_candidate(opening, qualification["game"], "NavigateTo", qualification["recipe"])
    return dict(kind="bounded_development", prepared_sha256=prepared_sha, gpu_uuid=GPU1, device=str(device),
                witness_with_native_control=pair["witness"], guard_released_with_witness=True,
                blocked_without_witness=True, sidetable_guard_unaffected=True, non_kitchen_recipe_replayed=True,
                gpu_policy_inference=True, ledger=ledger.snapshot())


if __name__ == "__main__":
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1 or OUTPUT.exists():
        raise PermissionError("unique smoke output and an exact GPU1 UUID are required")
    OWNERSHIP.mkdir(parents=True, exist_ok=True)
    with (OWNERSHIP / "gpu1.lock").open("a+b") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = subprocess.check_output(["nvidia-smi", "-i", GPU1, "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"], text=True)
        if int(free) < 1024:
            raise RuntimeError("GPU1 has less than 1 GiB for the bounded inference smoke")
        result = smoke()
        durable_write(OUTPUT, encoded(result), exclusive=True)
        OUTPUT.chmod(0o444)
        print(json.dumps(result, sort_keys=True))
