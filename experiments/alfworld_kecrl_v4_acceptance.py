"""Paired, train-tree-only native acceptance for the v4 CPU release."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import multiprocessing
from time import monotonic

from experiments.alfworld_kecrl_v3_production import game_path, local_path, replay_arm
from experiments.alfworld_kecrl_v38_custody import stage1_binding
from experiments.alfworld_kecrl_v4_custody import cpu_only, publish, readonly, scope, score_sandbox, sha, shard
from experiments.alfworld_kecrl_v4_driver import BoundPolicy, CONFIG, gate_summary, plan_development, reuse_episode, sandbox
from experiments.alfworld_kecrl_v4_formal import prepare_row, validate_modules
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter, InteractionLedger, official_textworld
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def parent_inputs(pins):
    parent, binding = stage1_binding(pins["parent_binding"], pins["parent_binding_sha256"], pins["parent_freeze_sha256"])
    if parent["matrix"] != pins["matrix"]:
        raise PermissionError("candidate matrix differs from scientific authorization")
    return parent["protocol"], binding


def probe_rows(binding, seed):
    source = binding["runs"][f"Full:{seed}:default:0:trivalent"]
    return {task: {key: row[key] for key in ("probe", "surface_probe")} for task, row in source.items()}


def prepare_isolated(args):
    protocol, row, role, scratch = args
    cpu_only(1)
    sandbox(scratch)
    return prepare_row(protocol, row, role)


def run_static(args):
    keys, n, k, pins, protocol, prepared, acquisition, binding_sha, output = args
    from experiments.alfworld_kecrl_v4_supervisor import run_cell
    output.mkdir(parents=True, exist_ok=True)
    identity = scope(sha(CONFIG), binding_sha)
    receipts = []
    for key in shard(keys, n, k):
        arguments = (pins, protocol, prepared, acquisition, key, binding_sha)
        sealed = run_cell(output, "train", key, identity, 0., arguments)
        run = readonly(output / "train" / key / "seal.json", sealed["sha256"])["payload"]
        pin = sha256(encoded(run)).hexdigest()
        wall = sealed["seconds"]
        receipts.append(dict(cell=key, sha256=pin, seconds=wall))
        print(json.dumps(dict(cell=key, seconds=wall, success=sum(r["outcome"] == "success" for r in run["evaluation"]),
                              false_positives=sum(r["diagnostic"].get("false_positive_observations", 0)
                                                  for r in run["evaluation"]))), flush=True)
    return receipts


def score_cost_proxy(args):
    protocol, plan, run, output = args
    import torch
    cpu_only(1)
    from pathlib import Path
    score_sandbox(output, [], Path(protocol["corpus"]["root"]) / "train")
    registry = validate_modules(run)
    models = {module.digest: BoundPolicy.from_frozen(module.weights, torch.device("cpu")).eval().requires_grad_(False)
              for module in registry.values()}
    frozen = {entry["slot"]: entry for entry in run["snapshots"]}
    ledger = InteractionLedger(7200)
    started = monotonic()
    with torch.inference_mode():
        for task, rows in plan.items():
            for view in (frozen[task], run["snapshots"][-1]):
                arm = replay_arm(run["method"], run["arm_events"][:view["arm_cursor"]])
                active = {registry[label].key: registry[label] for label in view["modules"]}
                for i, row in enumerate(rows["evaluation"]):
                    path = game_path(protocol, row["game"], "development", row["sha256"])
                    adapter = ALFWorldAdapter(official_textworld(path), ledger, role="development", kind="reuse",
                                               episode_limit=60, game=row["game"])
                    try:
                        reuse_episode(adapter, f"{task}:{i}", view["known"], arm, active, models)
                    finally:
                        adapter.close()
    tally = ledger.snapshot()
    return dict(episodes=tally["resets"]["development"], interactions=tally["total"], seconds=monotonic()-started)


def acceptance(output):
    cpu_only(1)
    t0 = monotonic()
    output.mkdir(parents=True, exist_ok=False)
    pins = json.loads(CONFIG.read_bytes())
    gate = pins["development_gate"]
    seed = gate["seed"]
    parent, binding = parent_inputs(pins)
    protocol, plan = plan_development(parent, gate)
    plan_pin = publish(output / "plan.json", plan)
    acquisition = probe_rows(binding, seed)
    ctx = multiprocessing.get_context("spawn")
    jobs = [(protocol, row, role, output / "prepare" / str(index))
            for index, (row, role) in enumerate((row, role) for slot in plan.values()
                for field, role in (("training", "development"), ("qualification", "qualification")) for row in slot[field])]
    with ctx.Pool(12, maxtasksperchild=1) as pool:
        records = pool.map(prepare_isolated, jobs, chunksize=1)
    prepared = dict(plan=plan, records=records)
    prep_pin = publish(output / "prepared.json", prepared)
    ready = monotonic()
    keys = [f"{method}:{seed}:default:0:trivalent" for method in gate["methods"]]
    keys += [f"Full:{seed}:{order}:{rate}:{detector}" for order, rate, detector in
             (("reverse", "0", "trivalent"), ("default", "0.1", "trivalent"), ("default", "0.1", "closed_world"))]
    shared = (pins, protocol, prepared, acquisition, pins["parent_binding_sha256"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups = list(pool.map(run_static, [(keys, 4, i, *shared, output / "shards") for i in range(4)]))
    evaluated = monotonic()
    all_rows = {row["cell"]: {**row, "shard": k} for k, group in enumerate(groups) for row in group}
    paired = [keys[3], *keys[-3:]]
    subject = {
        cell: json.loads((output / "shards" / "train" / cell / "seal.json").read_bytes())["payload"]
        for cell, row in all_rows.items()
    }
    full_key = f"Full:{seed}:default:0:trivalent"
    with ctx.Pool(1, maxtasksperchild=1) as pool:
        proxy = pool.apply(score_cost_proxy, ((protocol, plan, subject[full_key], output / "timing"),))
    serial = run_static((paired, 1, 0, *shared, output / "serial"))
    dev = [subject[cell] for cell in keys[:8]]
    result = gate_summary(dev, gate, evaluated - t0)
    result["gates"]["static_four_way_bytes"] = all(row["sha256"] == all_rows[row["cell"]]["sha256"] for row in serial)
    reverse = subject[keys[-3]]
    result["gates"]["reverse_independent"] = (
        [row["slot"] for row in reverse["snapshots"]] == protocol["orders"]["reverse"]
        and reverse["snapshots"][0] != subject[full_key]["snapshots"][0])
    result["gates"]["online_fp"] = all(sum(row["diagnostic"].get("false_positive_observations", 0)
                                           for row in subject[cell]["evaluation"]) > 0 for cell in keys[-2:])
    result["passed"] = all(result["gates"].values())
    receipt = dict(**result, plan_sha256=plan_pin, preparation_sha256=prep_pin, config_sha256=sha(CONFIG),
                   prepare_seconds=ready-t0, native_gate_seconds=evaluated-t0, elapsed_seconds=monotonic()-t0,
                   cells=[all_rows[cell] for cell in keys], serial=serial, terminal_cost_proxy=proxy)
    publish(output / "gate.json", receipt)
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    args = parser.parse_args()
    outcome = acceptance(local_path(args.output, ("tmp", "results/alfworld-kecrl-v1")))
    raise SystemExit(0 if outcome["passed"] else 2)
