"""Detached-friendly CPU static shards, shared preparation and one-shot scoring."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import multiprocessing
import os
from pathlib import Path
import signal
from time import monotonic

from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import local_path
from experiments.alfworld_kecrl_v3_scorer import validate_final
from experiments.alfworld_kecrl_v3_supervisor import _tie_to_parent
from experiments.alfworld_kecrl_v4_acceptance import parent_inputs, probe_rows
from experiments.alfworld_kecrl_v4_custody import (
    CELL_SECONDS, MATRIX_SECONDS, OUTPUT, check_prepared, cpu_only, exclusive, group_seal, matrix, preparation_barrier,
    publish, readonly, release, scope, score_sandbox, sha, shard, verify_stage2,
)
from experiments.alfworld_kecrl_v4_driver import CONFIG, plan_development, sandbox
from experiments.alfworld_kecrl_v4_formal import prepare_row, prepared_inputs, score_payload, train_payload
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def prepare_seed(args):
    source, pins, seed, root, identity = args
    cpu_only(1)
    scratch = root / "scratch" / "prepare" / str(seed)
    sandbox(scratch, additional=(root / "prepared",))
    protocol, plan = plan_development(source, {**pins["development_gate"], "seed": seed})
    records = [prepare_row(protocol, row, role)
               for current in plan.values() for field, role in (("training", "development"),
                                                               ("qualification", "qualification"))
               for row in current[field]]
    value = dict(identity=identity, seed=seed, plan=plan, records=records)
    prepared_inputs(plan, records)
    # The outer supervisor owns the publication directory. Only an isolated
    # scratch artifact crosses this boundary.
    publish(scratch / "prepared.json", value)
    return seed


def prepare_all(root, source, pins, seeds, identity, science_pins=None):
    def checked(seed, path, pin):
        expected = None if science_pins is None else science_pins[str(seed)]
        return check_prepared(readonly(path, pin), seed, identity, expected)

    with exclusive(root / "prepare.lock"):
        if (root / "prepare-seal.json").exists():
            saved = preparation_barrier(root, seeds, identity)
            for seed in seeds:
                checked(seed, root / "prepared" / f"{seed}.json", saved[str(seed)])
            return saved
        prepared = root / "prepared"
        prepared.mkdir(parents=True, exist_ok=True)
        to_build, references = [], {}
        for seed in seeds:
            target = prepared / f"{seed}.json"
            if target.exists():
                pin = sha(target)
                value = checked(seed, target, pin)
                prepared_inputs(value["plan"], value["records"])
                references[str(seed)] = pin
            else:
                to_build.append((source, pins, seed, root, identity))
        context = multiprocessing.get_context("spawn")
        if to_build:
            with context.Pool(len(to_build), maxtasksperchild=1) as pool:
                for seed in pool.imap_unordered(prepare_seed, to_build):
                    scratch_file = root / "scratch" / "prepare" / str(seed) / "prepared.json"
                    payload = checked(seed, scratch_file, sha(scratch_file))
                    references[str(seed)] = publish(prepared / f"{seed}.json", payload)
        publish(root / "prepare-seal.json", dict(identity=identity, seeds=references))
        return references


@contextmanager
def clock_lock(root):
    path = root / "wall-clock.lock"
    handle = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(handle, fcntl.LOCK_EX)
        clock = root / "wall-clock.json"
        current = json.loads(clock.read_bytes()) if clock.exists() else {}
        yield current
        durable_write(clock, encoded(current))
    finally:
        os.close(handle)


@contextmanager
def budget(root, stage, cell, upstream=0.):
    key = f"{stage}:{cell}"
    limit = CELL_SECONDS - upstream
    started = monotonic()
    with clock_lock(root) as running:
        if key in running or limit <= 0 or sum(running.values()) + limit > MATRIX_SECONDS:
            raise PermissionError("elapsed budget exhausted or prior cell invocation is unreconciled")
        running[key] = limit
    try:
        yield limit
    finally:
        elapsed = monotonic() - started
        with clock_lock(root) as running:
            running[key] = elapsed


def child(stage, scratch, inputs, parent=None):
    _tie_to_parent(os.getppid() if parent is None else parent)
    os.setsid()
    cpu_only(1)
    if stage == "train":
        pins, protocol, prepared, acquisition, cell, binding_sha = inputs
        result, _ = train_payload(pins, protocol, prepared, acquisition, cell, binding_sha, scratch)
    else:
        protocol, run_path, run_pin, manifest_path, manifest_pin, cell = inputs
        tree = Path(protocol["corpus"]["root"]) / "valid_unseen"
        score_sandbox(scratch, [run_path, manifest_path], tree)
        run = readonly(run_path, run_pin)["payload"]
        if run["cell"] != cell:
            raise PermissionError("terminal input points to a different cell")
        manifest = readonly(manifest_path, manifest_pin)
        validate_final(protocol, manifest)
        result = score_payload(run, protocol, manifest[str(run["seed"])])
    publish(scratch / "scientific.json", result)


def supervised(stage, scratch, inputs, limit):
    context = multiprocessing.get_context("spawn")
    process = context.Process(target=child, args=(stage, scratch, inputs, os.getpid()))
    process.start()
    try:
        process.join(limit)
    finally:
        if process.is_alive():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                process.kill()
            process.join()
    if process.exitcode == -signal.SIGKILL:
        raise TimeoutError("cell wall-clock watchdog expired")
    if process.exitcode != 0:
        raise RuntimeError(f"isolated cell exited {process.exitcode}")
    artifact = scratch / "scientific.json"
    return readonly(artifact, sha(artifact))


def run_cell(root, stage, cell, identity, upstream, args):
    out = root / stage / cell
    with exclusive(out / "cell.lock"):
        seal = out / "seal.json"
        if seal.exists():
            record = readonly(seal, sha(seal))
            if record["identity"] != identity or record["stage"] != stage or record["payload"]["cell"] != cell:
                raise PermissionError("cell seal provenance differs")
            return dict(sha256=sha(seal), seconds=record["seconds"])
        marker_name = "final-evaluation-started.json" if stage == "score" else "training-started.json"
        if (out / marker_name).exists():
            raise PermissionError("an already claimed cell requires central audit before any recovery")
        scratch = root / "scratch" / stage / cell
        started = monotonic()
        with budget(root, stage, cell, upstream) as limit:
            publish(out / marker_name, dict(stage=stage, cell=cell, identity=identity, max_seconds=limit))
            payload = supervised(stage, scratch, args, limit - (monotonic() - started))
        elapsed = monotonic() - started
        if elapsed + upstream > CELL_SECONDS:
            raise TimeoutError("training plus scoring exceeds the per-cell wall-clock limit")
        pin = publish(seal, dict(stage=stage, identity=identity, seconds=elapsed, payload=payload))
        return dict(sha256=pin, seconds=elapsed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("train", "score"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--aggregate-seal", action="store_true")
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--binding", required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--stage1-seal-sha")
    parser.add_argument("--permit")
    parser.add_argument("--permit-sha")
    args = parser.parse_args()
    cpu_only(args.workers)
    if args.stage == "train" and any((args.stage1_seal_sha, args.permit, args.permit_sha)):
        raise PermissionError("Stage 1 refuses any Stage 2 reference")
    if args.prepare_only and (args.stage != "train" or args.aggregate_seal):
        parser.error("the preparation barrier is a separate Stage 1 operation")
    freeze = release(args.freeze_sha, args.binding, args.binding_sha)
    pins = json.loads(CONFIG.read_bytes())
    source, parent = parent_inputs(pins)
    keys = matrix(pins, source["seeds"])
    if keys != freeze["cells"]:
        raise PermissionError("execution order does not match the frozen static partition")
    identity = scope(args.freeze_sha, args.binding_sha)
    output = local_path(OUTPUT, ("checkpoints/alfworld-kecrl-v1",))
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare_all(output, source, pins, source["seeds"], identity, freeze["prepared_seeds_science_sha256"])
        return
    upstream = None
    if args.stage == "score":
        if not all((args.stage1_seal_sha, args.permit, args.permit_sha)):
            parser.error("Stage 2 requires all three independent authorization pins")
        upstream, manifest, manifest_sha = verify_stage2(
            output, identity, keys, args.stage1_seal_sha, local_path(args.permit, ("configs",)), args.permit_sha)
        identity = dict(**identity, stage1_seal_sha256=args.stage1_seal_sha, permit_sha256=args.permit_sha,
                        manifest_sha256=manifest_sha)
    if args.aggregate_seal:
        with exclusive(output / f"{args.stage}-aggregate.lock"):
            print(group_seal(output, args.stage, keys, args.num_shards, identity, upstream=upstream))
        return
    assigned = shard(keys, args.num_shards, args.shard_index)
    if args.stage == "train":
        prepared = preparation_barrier(output, source["seeds"], identity)
    done, started = {}, monotonic()
    marker = output / args.stage / f"shard-{args.num_shards}-{args.shard_index}.json"
    for cell in assigned:
        seed = int(cell.split(":")[1])
        if args.stage == "train":
            stage1 = check_prepared(readonly(output / "prepared" / f"{seed}.json", prepared[str(seed)]),
                                    seed, identity, freeze["prepared_seeds_science_sha256"][str(seed)])
            roles = pins["development_gate"]["floor_folds"]
            floors = {**source["corpus"]["floorplans"], "development": sorted((*roles["training"], *roles["evaluation"])),
                      "qualification": roles["qualification"]}
            protocol = {**source, "corpus": {**source["corpus"], "floorplans": floors}}
            inputs = (pins, protocol, stage1, probe_rows(parent, seed), cell, args.binding_sha)
            used = 0.
        else:
            reference = upstream["cells"][cell]
            path = output / "train" / cell / "seal.json"
            inputs = (source, path, reference["sha256"], manifest, manifest_sha, cell)
            used = reference["seconds"]
        done[cell] = run_cell(output, args.stage, cell, identity, used, inputs)
        print(json.dumps(dict(stage=args.stage, cell=cell, **done[cell])), flush=True)
    if marker.exists():
        old = readonly(marker, sha(marker))
        if old["identity"] != identity or old["assigned"] != assigned or old["cells"] != done or old["exit_code"] != 0:
            raise PermissionError("existing shard receipt differs from completed cells")
    else:
        publish(marker, dict(identity=identity, assigned=assigned, cells=done, exit_code=0, started=started, ended=monotonic()))


if __name__ == "__main__":
    main()
