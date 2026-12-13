"""GPU headroom admission and serial Stage 1/Stage 2 supervision."""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
import os
import re
import signal
import stat
import subprocess
import sys
from time import monotonic
from xml.etree import ElementTree

from experiments.alfworld_kecrl_v1_evaluator import digest
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, ROOT, cells, local_path, pinned_json
from experiments.alfworld_kecrl_v3_scorer import validate_final
from experiments.alfworld_kecrl_v3_supervisor import OWNERSHIP, WallClock, _tie_to_parent, check_boundary, quarantine, watchdog, worker_limit
from experiments.alfworld_kecrl_v37_production import audit_training, checkpoint_binding, train
from experiments.alfworld_kecrl_v37_scorer import score_cell
from experiments.alfworld_kecrl_v38_custody import (
    BINDINGS, CONTROL, GPU1, GPU_LOCKS, LEGACY_CLOCK, MIN_FREE_MIB, STAGE1_SEAL, device_node, device_provenance,
    inspect_cell, isolate, isolate_training, phase_cells, require_unreleased, run_directory, seal_stage1, stage1_binding,
    verified_inputs,
)
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def gpu_snapshot(uuid):
    if uuid not in GPU_LOCKS:
        raise PermissionError("unapproved GPU UUID")
    report = ElementTree.fromstring(subprocess.check_output(["nvidia-smi", "-i", uuid, "-q", "-x"], text=True))
    cards = report.findall("gpu")
    if len(cards) != 1 or cards[0].findtext("uuid") != uuid:
        raise PermissionError("nvidia-smi did not return the selected physical GPU")
    gpu = cards[0]
    memory = {}
    for field in ("total", "used", "free"):
        reading = re.fullmatch(r"(\d+) MiB", gpu.findtext(f"fb_memory_usage/{field}", "").strip())
        if reading is None:
            raise RuntimeError("nvidia-smi framebuffer memory reading is missing")
        memory[f"memory_{field}_mib"] = int(reading[1])
    return dict(gpu_uuid=uuid, minor_number=int(gpu.findtext("minor_number")),
                product=gpu.findtext("product_name"), driver=report.findtext("driver_version"),
                utilization=gpu.findtext("utilization/gpu_util"), **memory,
                processes=[{item.tag: item.text for item in process} for process in gpu.findall("processes/process_info")])


def admit_gpu(uuid, cell):
    snapshot = gpu_snapshot(uuid)
    print(json.dumps({"event": "gpu_launch_snapshot", "cell": cell, **snapshot}, ensure_ascii=False), flush=True)
    if snapshot["memory_free_mib"] < MIN_FREE_MIB:
        raise PermissionError(f"GPU admission needs {MIN_FREE_MIB} MiB free; got {snapshot['memory_free_mib']} MiB")
    return snapshot


def lock_path(uuid):
    return local_path(OWNERSHIP / GPU_LOCKS[uuid], (CHECKPOINTS,))


@contextmanager
def locked(uuid):
    path = lock_path(uuid)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PermissionError(f"ALFWorld lease already held for {uuid}") from None
        yield lease


def require_lease(uuid):
    path = lock_path(uuid)
    try:
        token = os.fstat(int(os.environ["ALFWORLD_V38_LOCK_FD"]))
        with path.open("rb") as other:
            expected = os.fstat(other.fileno())
            if (token.st_dev, token.st_ino) == (expected.st_dev, expected.st_ino):
                try:
                    fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return
    except (KeyError, ValueError, OSError) as exc:
        raise PermissionError("missing supervisor device lease") from exc
    raise PermissionError("invalid supervisor device lease")


def wall_clock(config, opts):
    legacy_path = local_path(LEGACY_CLOCK, (CHECKPOINTS,))
    if digest(legacy_path) != config["legacy_wall_clock_sha256"]:
        raise PermissionError("v3.7 wall-clock accounting changed after the device revision")
    legacy = WallClock(legacy_path, dict(freeze=config["parent_sha256"], binding=opts.binding_sha))
    path = local_path(CONTROL / "wall-clock.json", (CHECKPOINTS,))
    clock = WallClock(path, dict(freeze=opts.freeze_sha, binding=opts.binding_sha))
    if not path.exists():
        clock.runs.update(legacy.runs)
    if any(clock.runs.get(cell, 0) < elapsed for cell, elapsed in legacy.runs.items()):
        raise PermissionError("v3.8 wall clock dropped historical reservations")
    return clock


def child(opts, config, binding):
    scoring = opts.stage == "score"
    uuid = GPU1 if scoring else opts.gpu_uuid
    require_lease(uuid)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ("" if scoring else uuid):
        raise PermissionError("child CUDA visibility differs from the supervised binding")
    if opts.cell not in cells(config):
        raise PermissionError("cell not in authorized matrix")
    import torch

    directory = local_path(run_directory(opts.cell), (CHECKPOINTS,))
    torch.set_num_threads(1)
    if scoring:
        journal, reference = verified_inputs(config, binding, opts.cell, opts.freeze_sha, opts.binding_sha,
                                             opts.stage1_seal_sha, opts.permit, opts.permit_sha)
        scratch = local_path(CONTROL / "scratch" / directory.name, (CHECKPOINTS,))
        isolate("score", directory, scratch)
        manifest = pinned_json(local_path(reference["path"], BINDINGS), reference["sha256"])
        validate_final(config["protocol"], manifest)
        with torch.inference_mode():
            output = score_cell(journal, config["protocol"], manifest, torch.device("cpu"))
    else:
        require_unreleased()
        if opts.cell in config["legacy_seals_sha256"] or (directory / "training-seal.json").exists():
            raise PermissionError("sealed cell must not be replayed")
        provenance = device_provenance(opts.cell, opts.freeze_sha, opts.binding_sha)
        if provenance["gpu_uuid"] != uuid:
            raise PermissionError("training GPU differs from device provenance")
        snapshot = dict(gpu_uuid=uuid, minor_number=opts.device_minor)
        node_stat = device_node(snapshot).stat()
        if not stat.S_ISCHR(node_stat.st_mode) or os.minor(node_stat.st_rdev) != opts.device_minor:
            raise PermissionError("invalid NVIDIA device node")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("exactly one bound CUDA device is required")
        device = torch.device("cuda:0")
        torch.empty(0, device=device)
        scratch = local_path(directory / "scratch", (CHECKPOINTS,))
        isolate_training(directory, scratch, snapshot)
        result = train(config, binding, opts.cell, opts.binding_sha, opts.freeze_sha, device,
                       opts.workers, directory, opts.stop_after)
        output = result["audit"]
    print(json.dumps(output, ensure_ascii=False), flush=True)


def run_cell(opts, config, binding, cell, lease, legacy_lease):
    if cell not in cells(config):
        raise PermissionError("cell not in authorized matrix")
    scoring = opts.stage == "score"
    directory = local_path(run_directory(cell), (CHECKPOINTS,))
    args = [sys.executable, "-m", "experiments.alfworld_kecrl_v38_supervisor", "--child", "--stage", opts.stage,
            "--cell", cell, "--workers", str(opts.workers), "--binding", opts.binding,
            "--binding-sha", opts.binding_sha, "--freeze-sha", opts.freeze_sha]
    marker = directory / "final-evaluation-started.json"
    if scoring:
        if marker.exists():
            raise PermissionError("Stage 2 already started; no automatic replay")
        verified_inputs(config, binding, cell, opts.freeze_sha, opts.binding_sha,
                        opts.stage1_seal_sha, opts.permit, opts.permit_sha)
        scratch = local_path(CONTROL / "scratch" / directory.name, (CHECKPOINTS,))
        args += ["--stage1-seal-sha", opts.stage1_seal_sha, "--permit", opts.permit, "--permit-sha", opts.permit_sha]
    else:
        require_unreleased()
        if cell in config["legacy_seals_sha256"] or (directory / "training-seal.json").is_file():
            _, receipt = inspect_cell(config, binding, cell, opts.freeze_sha, opts.binding_sha)
            print(f"skip {cell} ({receipt['device']['revision']})", flush=True)
            return
        if local_path(STAGE1_SEAL, (CHECKPOINTS,)).exists():
            raise PermissionError("Stage 1 matrix already sealed")
        if (directory / "inflight.json").exists():
            quarantine(directory)
        protocol = config["protocol"]
        caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}
        _, _, order, rate, _ = cell.split(":")

        def validate(state):
            audit_training(dict(mode="formal", order=order, fp_rate=float(rate), caps=caps,
                                ledger=state["ledger"], events=state["events"], probes=state["probes"]),
                           protocol, binding["runs"][cell])

        state = check_boundary(directory, checkpoint_binding(cell, opts.binding_sha, opts.freeze_sha, opts.workers),
                               complete_check=validate)
        if state and not (directory / "device-provenance-v38.json").is_file():
            raise PermissionError("checkpoint has no recorded physical GPU")
        snapshot = admit_gpu(opts.gpu_uuid, cell)
        device_provenance(cell, opts.freeze_sha, opts.binding_sha, opts.gpu_uuid)
        scratch = local_path(directory / "scratch", (CHECKPOINTS,))
        args += ["--gpu-uuid", opts.gpu_uuid, "--device-minor", str(snapshot["minor_number"])]
        if opts.stop_after is not None:
            args += ["--stop-after", str(opts.stop_after)]
        print(f"run {cell}", flush=True)

    scratch.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if scoring else opts.gpu_uuid, ALFWORLD_V38_LOCK_FD=str(lease.fileno()),
               OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch),
               CUDA_CACHE_PATH=str(scratch), XDG_CACHE_HOME=str(scratch))
    clock = wall_clock(config, opts)
    reservation, started, process = clock.reserve(cell), monotonic(), None
    parent = os.getpid()

    def stop(*_):
        raise InterruptedError("supervisor interrupted")

    previous = signal.signal(signal.SIGTERM, stop)
    try:
        if scoring:
            durable_write(marker, encoded(dict(cell=cell, stage1_seal=opts.stage1_seal_sha, permit=opts.permit_sha)), exclusive=True)
        inherited = tuple(sorted({lease.fileno(), legacy_lease.fileno()}))
        process = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, pass_fds=inherited, start_new_session=True,
                                   preexec_fn=lambda: _tie_to_parent(parent))
        status = watchdog(process, max(0., reservation - (monotonic() - started)))
        if status:
            raise subprocess.CalledProcessError(status, args)
    finally:
        signal.signal(signal.SIGTERM, previous)
        if process is not None and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
        clock.settle(cell, reservation, monotonic() - started)
        if not scoring and (directory / "inflight.json").exists():
            quarantine(directory)


def supervise(opts, config, binding):
    if os.environ.get("KECRL_ROOT") != str(ROOT) or os.environ.get("TMPDIR") != str(ROOT / "tmp"):
        raise PermissionError("use scripts/with_storage.sh from the project root")
    local_path(CONTROL, (CHECKPOINTS,)).mkdir(parents=True, exist_ok=True)
    with ExitStack() as locks:
        # v3.7 uses this lease over the same run directories. Keep it held on GPU0 too.
        legacy = locks.enter_context(locked(GPU1))
        lease = legacy if opts.gpu_uuid in (None, GPU1) else locks.enter_context(locked(opts.gpu_uuid))
        if opts.phase:
            primary, secondary = phase_cells(config)
            if opts.phase == "B":
                if not all((run_directory(cell) / "training-seal.json").is_file() for cell in primary):
                    raise PermissionError("Stage B requires all 40 primary cells sealed")
                for cell in primary:
                    inspect_cell(config, binding, cell, opts.freeze_sha, opts.binding_sha)
            selected = primary if opts.phase == "A" else secondary
        else:
            selected = (opts.cell,)
        for cell in selected:
            run_cell(opts, config, binding, cell, lease, legacy)
        if opts.stage == "train" and not local_path(STAGE1_SEAL, (CHECKPOINTS,)).exists():
            pin = seal_stage1(config, binding, opts.freeze_sha, opts.binding_sha)
            if pin:
                print(f"stage1-seal sha256: {pin}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("train", "score"))
    parser.add_argument("--binding", required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--cell")
    selection.add_argument("--phase", choices=("A", "B"))
    parser.add_argument("--gpu-uuid", choices=GPU_LOCKS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stop-after", type=int, choices=range(1, 13))
    parser.add_argument("--stage1-seal-sha")
    parser.add_argument("--permit")
    parser.add_argument("--permit-sha")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--device-minor", type=int, help=argparse.SUPPRESS)
    opts = parser.parse_args()
    worker_limit(opts.workers)
    scoring = opts.stage == "score"
    permits = (opts.stage1_seal_sha, opts.permit, opts.permit_sha)
    if (scoring and (not all(permits) or opts.gpu_uuid or opts.phase or opts.stop_after is not None)
            or not scoring and (any(permits) or not opts.gpu_uuid)
            or opts.phase and (opts.child or opts.stop_after is not None)
            or (opts.device_minor is not None) != (opts.child and not scoring)):
        parser.error("choose a bound GPU for training or an independent CPU scoring permit")
    config, binding = stage1_binding(opts.binding, opts.binding_sha, opts.freeze_sha)
    if opts.child:
        child(opts, config, binding)
    else:
        supervise(opts, config, binding)


if __name__ == "__main__":
    main()
