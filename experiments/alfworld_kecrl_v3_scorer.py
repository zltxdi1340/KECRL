"""Independent CPU scorer. Open the final manifest only after every run is sealed."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace

from experiments.alfworld_kecrl_baselines_v1 import CausalHRL
from experiments.alfworld_kecrl_planner_v1 import BackwardPlanner
from experiments.alfworld_kecrl_v1_evaluator import digest, summarize
from experiments.alfworld_kecrl_v3_production import (
    CHECKPOINTS, HASH, audit_training, cell_key, cells, frozen_episode, load_binding, local_path, pinned_json, replay_arm,
)
from experiments.alfworld_kecrl_v3_workers import split_for
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, COUNTERS, ROLES, InteractionLedger, official_textworld


def verify_seals(config, binding, index, freeze_sha, binding_sha, *, keep=None):
    wanted = cells(config)
    if set(index) != wanted:
        raise PermissionError("every authorized run must be independently sealed before final access")
    seals = {}
    for key, row in sorted(index.items()):
        path = local_path(row["path"], (CHECKPOINTS,))
        seal = pinned_json(path, row["sha256"])
        identity = cell_key(seal["method"], seal["seed"], seal["order"], seal["fp_rate"], seal["detector"])
        if (seal.get("mode") != "formal" or seal.get("sealed") is not True or seal["cell"] != key or identity != key
                or seal["binding_sha256"] != binding_sha or seal["freeze_sha256"] != freeze_sha):
            raise PermissionError("seal is incomplete or belongs to another execution")
        audit_training(seal, config["protocol"], binding["runs"][key])
        if keep is None or key == keep:
            seals[key] = seal
    return seals


def sealed_inputs(binding_path, binding_sha, freeze_sha, seal_index_path, seal_index_sha, *, keep=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("independent scoring requires an explicitly CPU-only process")
    config, binding = load_binding(binding_path, binding_sha, freeze_sha)
    index = pinned_json(local_path(seal_index_path, ("configs", "results/alfworld-kecrl-v1")), seal_index_sha)
    if keep is not None and keep not in index:
        raise PermissionError("requested scoring cell not authorized")
    seals = verify_seals(config, binding, index, freeze_sha, binding_sha, keep=keep)
    final = binding["sealed_final_manifest"]
    manifest = pinned_json(local_path(final["path"], ("configs", "results/alfworld-kecrl-v1")), final["sha256"])
    return config, seals, manifest


def validate_final(protocol, manifest):
    split = split_for(protocol)
    tasks = {task["id"]: task for task in protocol["tasks"]}
    if set(manifest) != {str(seed) for seed in protocol["seeds"]}:
        raise PermissionError("final manifest differs from the seed matrix")
    seen = {}
    for groups in manifest.values():
        if set(groups) != set(tasks):
            raise PermissionError("final manifest task coverage differs")
        for task, rows in groups.items():
            games = {row["game"] for row in rows}
            if len(rows) != 5 or len(games) != 5:
                raise PermissionError("five distinct bound final episodes required")
            for row in rows:
                game = row["game"]
                split.validate(game, "final_test")
                if (Path(game).parts[1].rsplit("-", 4)[0] != tasks[task]["family"]
                        or sha256(game.encode()).digest()[0] % 2 != tasks[task]["shard"]
                        or not isinstance(row["sha256"], str) or not HASH.fullmatch(row["sha256"])
                        or seen.setdefault(game, row["sha256"]) != row["sha256"]):
                    raise PermissionError("final scene does not match task or consistent payload pin")


def evaluation_ledger(seal, final):
    if (final["steps"]["reuse"] > 7200 or any(final["steps"][kind] for kind in COUNTERS if kind != "reuse")
            or any(final["resets"][role] for role in ROLES if role != "final_test") or final["resets"]["final_test"] != 120
            or final["total"] != sum(final["steps"].values())):
        raise PermissionError("sealed final interaction reserve or role violated")
    used = seal["ledger"]
    steps = {kind: used["steps"][kind] + final["steps"][kind] for kind in COUNTERS}
    resets = {role: used["resets"][role] + final["resets"][role] for role in ROLES}
    total = sum(steps.values())
    if total != used["total"] + final["total"] or total > used["limit"]:
        raise PermissionError("combined budget exceeds frozen allowance")
    return dict(steps=steps, resets=resets, total=total, limit=used["limit"])


def audit_final_journal(seal, ledger, rows, scores):
    episodes = {}
    steps = 0
    for index, event in enumerate(ledger.events):
        if event["event"] == "reset":
            if event["role"] != "final_test" or event["kind"] != "reuse":
                raise PermissionError("unauthorized final reset")
            episodes[index] = dict(game=event["game"], steps=0, reward=0, done=False)
        else:
            episode = episodes[event["episode"]]
            if event["event"] != "step" or episode["done"] or episode["steps"] >= 60 or event["reward"] not in (0, 1):
                raise PermissionError("invalid final step receipt")
            episode.update(steps=episode["steps"] + 1, reward=event["reward"], done=event["terminated"] or event["truncated"])
            steps += 1
    if steps != ledger.total or len(episodes) != len(scores) or len(episodes) != ledger.snapshot()["resets"]["final_test"]:
        raise PermissionError("final journal/ledger totals disagree")
    expected = {(task, row["game"], stage) for task, paths in rows.items() for row in paths for stage in ("online", "final")}
    for episode, score in zip(episodes.values(), scores, strict=True):
        role, game, task, stage, outcome = score
        if (role != "final_test" or game != episode["game"] or (task, game, stage) not in expected
                or (outcome == "success") != (episode["reward"] == 1)):
            raise PermissionError("final score is not a bound native receipt")
        expected.remove((task, game, stage))
    if expected:
        raise PermissionError("final episode coverage incomplete")
    return evaluation_ledger(seal, ledger.snapshot())


def score_cell(seal, protocol, manifest, device):
    ledger = InteractionLedger(7200)
    root = Path(protocol["corpus"]["root"])
    snapshots = {view["task"]: view for view in seal["snapshots"]}
    scores = []
    for task, rows in manifest[str(seal["seed"])].items():
        for stage in ("online", "final"):
            view = snapshots[task] if stage == "online" else seal["snapshots"][-1]
            arm = replay_arm(seal["method"], seal["arm_events"][:view["arm_events"]])
            banks = {scope: SimpleNamespace(evolution=SimpleNamespace(confirmed_mechanism_ids=lambda ids=tuple(ids): ids))
                     for scope, ids in view["knowledge"].items()}
            planner = BackwardPlanner(banks, binary=seal["detector"] == "closed_world",
                                      alternative_open_rule=arm.absent_parent_witness if isinstance(arm, CausalHRL) else None)
            for index, row in enumerate(rows):
                game = row["game"]
                path = local_path(root / game, (root / Path(game).parts[0],))
                if digest(path) != row["sha256"]:
                    raise PermissionError("final game payload does not match its sealed pin")
                adapter = ALFWorldAdapter(official_textworld(path), ledger, role="final_test", kind="reuse",
                                           episode_limit=60, fp_rate=seal["fp_rate"], noise_seed=seal["seed"], game=game)
                try:
                    outcome, _ = frozen_episode(adapter, f"{task}:{index}", 60, planner, arm, view["modules"], device)
                    scores.append(("final_test", game, task, stage, outcome))
                finally:
                    adapter.close()
    total = audit_final_journal(seal, ledger, manifest[str(seal["seed"])], scores)
    owners = {row["game"]: True for row in seal["events"] if row["event"] == "reset" and row["kind"] == "training"}
    metrics = summarize(scores, total, owners, seal["snapshots"][-1]["modules"])
    return dict(cell=seal["cell"], metrics=metrics, ledger=total, scores=scores, native_final_journal=ledger.events)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binding_path")
    parser.add_argument("seal_index_path")
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--seal-index-sha", required=True)
    parser.add_argument("--cell", required=True)
    opts = parser.parse_args()
    from experiments.alfworld_kecrl_v3_supervisor import require_lease
    require_lease()
    config, seals, manifest = sealed_inputs(opts.binding_path, opts.binding_sha, opts.freeze_sha,
                                            opts.seal_index_path, opts.seal_index_sha, keep=opts.cell)
    validate_final(config["protocol"], manifest)
    import torch
    torch.set_num_threads(1)
    with torch.inference_mode():
        result = score_cell(seals[opts.cell], config["protocol"], manifest, torch.device("cpu"))
    print(json.dumps(result, ensure_ascii=False))
