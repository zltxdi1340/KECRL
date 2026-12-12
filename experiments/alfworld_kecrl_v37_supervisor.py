"""Budgeted Stage 1 training and separately authorized read-only Stage 2."""

import argparse
import fcntl
from hashlib import sha256
import json
import os
import signal
import subprocess
import sys
from time import monotonic

from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, GPU1, ROOT, cells, local_path
from experiments.alfworld_kecrl_v3_supervisor import OWNERSHIP, WallClock, _tie_to_parent, check_boundary, quarantine, watchdog, worker_limit
from experiments.alfworld_kecrl_v37_custody import CONTROL, STAGE1_SEAL, require_unreleased, run_directory, stage1_binding
from experiments.alfworld_kecrl_v37_production import audit_training, checkpoint_binding
from experiments.alfworld_kecrl_v37_scorer import inspect_run, verified_inputs
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def require_gpu_idle():
    owners = subprocess.check_output(["nvidia-smi", "-i", GPU1, "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    if owners.strip():
        raise PermissionError("GPU1 is occupied by another compute process")


def seal_stage1(config, binding, freeze_sha, binding_sha):
    """Publish the complete matrix inventory only after auditing every committed cell."""
    seal_path = local_path(STAGE1_SEAL, (CHECKPOINTS,))
    if seal_path.exists():
        raise PermissionError("Stage 1 matrix already sealed")
    paths = {cell: local_path(run_directory(cell) / "training-seal.json", (CHECKPOINTS,))
             for cell in sorted(cells(config))}
    if not all(path.is_file() for path in paths.values()):
        return None
    require_unreleased()
    rows = {}
    for cell, path in paths.items():
        if path.stat().st_mode & 0o222 or (path.parent / "inflight.json").exists() or (path.parent / "quarantined.json").exists():
            raise PermissionError("cannot seal an uncommitted cell")
        raw = path.read_bytes()
        row = inspect_run(config, binding, cell, json.loads(raw), freeze_sha, binding_sha)
        rows[cell] = dict(path=str(path), sha256=sha256(raw).hexdigest(), **row)
    payload = encoded(dict(schema="alfworld-v37-stage1-seal", freeze_sha256=freeze_sha,
                           stage1_binding_sha256=binding_sha, runs=rows))
    durable_write(seal_path, payload, exclusive=True)
    seal_path.chmod(0o444)
    return sha256(payload).hexdigest()


def supervise(opts):
    worker_limit(opts.workers)
    scoring = opts.stage == "score"
    if os.environ.get("CUDA_VISIBLE_DEVICES") != ("" if scoring else GPU1):
        raise PermissionError("Stage 1 requires precisely GPU1; Stage 2 requires hidden GPUs")
    if os.environ.get("KECRL_ROOT") != str(ROOT) or os.environ.get("TMPDIR") != str(ROOT / "tmp"):
        raise PermissionError("use scripts/with_storage.sh from the project root")
    if scoring:
        if opts.stop_after is not None or not all((opts.permit, opts.permit_sha, opts.stage1_seal_sha)):
            raise PermissionError("Stage 2 requires a separate permit and Stage 1 seal pin")
    elif any((opts.permit, opts.permit_sha, opts.stage1_seal_sha)):
        raise PermissionError("Stage 1 must not receive Stage 2 arguments")
    config, binding = stage1_binding(opts.binding, opts.binding_sha, opts.freeze_sha)
    if opts.cell not in cells(config):
        raise PermissionError("cell not in authorized matrix")
    control = local_path(CONTROL, (CHECKPOINTS,))
    directory = local_path(run_directory(opts.cell), (CHECKPOINTS,))
    lease_path = local_path(OWNERSHIP / "gpu1.lock", (CHECKPOINTS,))
    control.mkdir(parents=True, exist_ok=True)
    lease_path.parent.mkdir(parents=True, exist_ok=True)
    with lease_path.open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PermissionError("GPU1 already reserved") from None
        marker = directory / "final-evaluation-started.json"
        args = [opts.binding, "--binding-sha", opts.binding_sha, "--freeze-sha", opts.freeze_sha, "--cell", opts.cell]
        if scoring:
            if marker.exists():
                raise PermissionError("Stage 2 already started; no automatic replay")
            verified_inputs(config, binding, opts.cell, opts.freeze_sha, opts.binding_sha, opts.stage1_seal_sha,
                            opts.permit, opts.permit_sha)
            scratch = local_path(control / "scratch" / directory.name, (CHECKPOINTS,))
            command = [sys.executable, "-m", "experiments.alfworld_kecrl_v37_scorer", *args, "--scratch", str(scratch),
                       "--stage1-seal-sha", opts.stage1_seal_sha, "--permit", opts.permit, "--permit-sha", opts.permit_sha]
        else:
            require_unreleased()
            if (ROOT / STAGE1_SEAL).exists():
                raise PermissionError("Stage 1 sealed; training is closed")
            if (directory / "inflight.json").exists():
                quarantine(directory)
            if (directory / "training-seal.json").exists():
                pin = seal_stage1(config, binding, opts.freeze_sha, opts.binding_sha)
                if pin:
                    print("stage1-seal sha256:", pin)
                    return
                raise PermissionError("cell sealed; submit a different authorized cell")
            protocol = config["protocol"]
            caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}
            _, _, order, rate, _ = opts.cell.split(":")

            def validate(state):
                audit_training(dict(mode="formal", order=order, fp_rate=float(rate), caps=caps,
                                    ledger=state["ledger"], events=state["events"], probes=state["probes"]),
                               protocol, binding["runs"][opts.cell])

            check_boundary(directory, checkpoint_binding(opts.cell, opts.binding_sha, opts.freeze_sha, opts.workers),
                           complete_check=validate)
            require_gpu_idle()
            scratch = local_path(directory / "scratch", (CHECKPOINTS,))
            command = [sys.executable, "-m", "experiments.alfworld_kecrl_v37_production", *args, "--workers", str(opts.workers)]
            if opts.stop_after is not None:
                command += ["--stop-after", str(opts.stop_after)]
        scratch.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, ALFWORLD_V35_LOCK_FD=str(lease.fileno()), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
                   TMPDIR=str(scratch), TEMP=str(scratch), TMP=str(scratch), CUDA_CACHE_PATH=str(scratch),
                   XDG_CACHE_HOME=str(scratch))
        clock = WallClock(control / "wall-clock.json", dict(freeze=opts.freeze_sha, binding=opts.binding_sha))
        reservation, started, process = clock.reserve(opts.cell), monotonic(), None
        parent = os.getpid()

        def stop(*_):
            raise InterruptedError("supervisor interrupted")

        previous = signal.signal(signal.SIGTERM, stop)
        try:
            if scoring:
                durable_write(marker, encoded(dict(cell=opts.cell, stage1_seal=opts.stage1_seal_sha, permit=opts.permit_sha)),
                              exclusive=True)
            process = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, pass_fds=(lease.fileno(),), start_new_session=True,
                                       preexec_fn=lambda: _tie_to_parent(parent))
            status = watchdog(process, max(0., reservation - (monotonic() - started)))
            if status:
                raise subprocess.CalledProcessError(status, command)
        finally:
            signal.signal(signal.SIGTERM, previous)
            if process is not None and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            clock.settle(opts.cell, reservation, monotonic() - started)
            if not scoring and (directory / "inflight.json").exists():
                quarantine(directory)
        if not scoring:
            pin = seal_stage1(config, binding, opts.freeze_sha, opts.binding_sha)
            if pin:
                print("stage1-seal sha256:", pin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("train", "score"))
    parser.add_argument("--binding", required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stop-after", type=int, choices=range(1, 13))
    parser.add_argument("--stage1-seal-sha")
    parser.add_argument("--permit")
    parser.add_argument("--permit-sha")
    supervise(parser.parse_args())
