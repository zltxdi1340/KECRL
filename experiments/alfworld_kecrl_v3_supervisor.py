"""One GPU1 process, persistent wall-time reservations and fail-closed recovery."""

import argparse
import ctypes
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, time_ns

from experiments.alfworld_kecrl_v3_checkpoint import SlotCheckpoint, durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, GPU1, METHODS, ROOT, cell_key, cells, load_binding, local_path
from src.environments.alfworld_kecrl_adapter_v3 import encoded


RUN_SECONDS = 4800
MATRIX_SECONDS = 160 * 3600
OWNERSHIP = CHECKPOINTS / "v35-supervision"


def worker_limit(workers):
    if type(workers) is not int or not 1 <= workers <= min(32, len(os.sched_getaffinity(0))):
        raise PermissionError("CPU worker cap exceeded")


def require_supervisor(workers):
    worker_limit(workers)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1:
        raise PermissionError("only GPU1 UUID may be visible")
    require_lease()


def require_lease():
    lock = local_path(OWNERSHIP / "gpu1.lock", (CHECKPOINTS,))
    try:
        token = os.fstat(int(os.environ["ALFWORLD_V35_LOCK_FD"]))
        expected = lock.stat()
        if (token.st_dev, token.st_ino) != (expected.st_dev, expected.st_ino):
            raise ValueError("wrong ownership file")
        with lock.open("rb") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
    except (KeyError, ValueError, OSError) as error:
        raise PermissionError("no valid supervisor ownership descriptor") from error
    raise PermissionError("GPU1 ownership lock not held")


class WallClock:
    def __init__(self, path, binding):
        self.path, self.binding = path, binding
        self.runs = {}
        if path.exists():
            envelope = json.loads(path.read_bytes())
            if envelope["binding"] != binding or sha256(encoded(envelope["runs"])).hexdigest() != envelope["sha256"]:
                raise PermissionError("matrix clock binding or digest mismatch")
            self.runs = envelope["runs"]
            if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= RUN_SECONDS
                   for value in self.runs.values()) or sum(self.runs.values()) > MATRIX_SECONDS:
                raise PermissionError("matrix clock outside limits")

    def save(self):
        durable_write(self.path, encoded(dict(binding=self.binding, runs=self.runs,
                                             sha256=sha256(encoded(self.runs)).hexdigest())))

    def reserve(self, key):
        seconds = min(RUN_SECONDS - self.runs.get(key, 0), MATRIX_SECONDS - sum(self.runs.values()))
        if seconds <= 0:
            raise TimeoutError("run or matrix wall-clock budget exhausted")
        self.runs[key] = self.runs.get(key, 0) + seconds
        self.save()
        return seconds

    def settle(self, key, reservation, elapsed):
        if not math.isfinite(elapsed) or elapsed < 0 or not 0 < reservation <= self.runs[key]:
            raise ValueError("invalid reservation settlement")
        self.runs[key] -= reservation - min(reservation, elapsed)
        self.save()


def check_boundary(directory, binding, *, complete_check=None):
    checkpoint = SlotCheckpoint(directory, binding)
    if checkpoint.pending.exists() or (directory / "quarantined.json").exists():
        raise PermissionError("quarantined partial slot cannot be resumed")
    state = checkpoint.restore()
    if state:
        if (not state["events"] or state["events"][-1]["event"] != "snapshot"
                or state["slots"] != sum(event["event"] == "snapshot" for event in state["events"])):
            raise PermissionError("checkpoint is not a complete slot boundary")
        if complete_check:
            complete_check(state)
    return state


def quarantine(directory):
    pending = directory / "inflight.json"
    if not pending.exists():
        return None
    raw = pending.read_bytes()
    archive = directory / "quarantine"
    archive.mkdir(exist_ok=True)
    marker = archive / f"{time_ns()}-inflight.json"
    durable_write(marker, raw, exclusive=True)
    durable_write(directory / "quarantined.json",
                  encoded(dict(record=str(marker), digest=sha256(raw).hexdigest(), reason="unreconciled native interactions")))
    return marker


def watchdog(process, timeout):
    try:
        return process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        raise TimeoutError("wall-clock watchdog stopped the entire process group") from None


def _tie_to_parent(parent):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0 or os.getppid() != parent:
        os._exit(125)


def supervise(opts):
    from experiments.alfworld_kecrl_v3_production import audit_training

    worker_limit(opts.workers)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1:
        raise PermissionError("supervisor requires the exact GPU1 UUID")
    if os.environ.get("KECRL_ROOT") != str(ROOT) or os.environ.get("TMPDIR") != str(ROOT / "tmp"):
        raise PermissionError("supervisor must run inside scripts/with_storage.sh")
    config, binding = load_binding(opts.manifest_binding_path, opts.binding_sha, opts.freeze_sha)
    key = cell_key(opts.method, opts.seed, opts.order, opts.fp_rate, opts.detector)
    if key not in cells(config):
        raise PermissionError("cell not authorized by the freeze")
    control = local_path(OWNERSHIP, (CHECKPOINTS,))
    directory = local_path(CHECKPOINTS / "v35-runs" / sha256(key.encode()).hexdigest(), (CHECKPOINTS,))
    control.mkdir(parents=True, exist_ok=True)
    with local_path(control / "gpu1.lock", (CHECKPOINTS,)).open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise PermissionError("GPU1 already reserved by a production run") from None
        scoring = opts.score_index is not None
        if scoring and (opts.stop_after is not None or not opts.score_index_sha or not (directory / "training-seal.json").is_file()):
            raise PermissionError("scoring requires the immutable seed seal, independent index and no stop cursor")
        score_marker = directory / "final-evaluation-started.json"
        if scoring and score_marker.exists():
            raise PermissionError("final evaluation already started; no automatic replay")
        if not scoring and (directory / "training-seal.json").exists():
            raise PermissionError("sealed cell cannot be retrained")
        if (directory / "inflight.json").exists():
            quarantine(directory)
        slots = binding["runs"][key]
        protocol = config["protocol"]
        caps = {**protocol["budget"]["per_position"], "reuse": protocol["budget"]["per_position"]["reuse"] - 600}

        def validate(state):
            audit_training(dict(mode="formal", order=opts.order, fp_rate=opts.fp_rate, caps=caps,
                                ledger=state["ledger"], events=state["events"], probes=state["probes"]),
                           protocol, slots)

        if not scoring:
            check_boundary(directory, dict(cell=key, binding=opts.binding_sha, freeze=opts.freeze_sha,
                                           workers=opts.workers, device="cuda:0", mode="formal"), complete_check=validate)
        clock = WallClock(local_path(control / "wall-clock.json", (CHECKPOINTS,)),
                          dict(freeze=opts.freeze_sha, central_binding=opts.binding_sha))
        command = [sys.executable, "-m", "experiments.alfworld_kecrl_v3_production", opts.method, str(opts.seed),
                   opts.order, str(opts.fp_rate), opts.manifest_binding_path, "--workers", str(opts.workers),
                   "--detector", opts.detector, "--freeze-sha", opts.freeze_sha, "--binding-sha", opts.binding_sha,
                   "--directory", str(directory)]
        if opts.stop_after is not None:
            command += ["--stop-after", str(opts.stop_after)]
        if scoring:
            command = [sys.executable, "-m", "experiments.alfworld_kecrl_v3_scorer", opts.manifest_binding_path,
                       opts.score_index, "--binding-sha", opts.binding_sha, "--freeze-sha", opts.freeze_sha,
                       "--seal-index-sha", opts.score_index_sha, "--cell", key]
        parent = os.getpid()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if scoring else GPU1, ALFWORLD_V35_LOCK_FD=str(lease.fileno()), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
        reservation = clock.reserve(key)
        began = monotonic()
        process = None

        def stop(*_):
            raise InterruptedError("supervisor interrupted")

        previous = signal.signal(signal.SIGTERM, stop)
        try:
            if scoring:
                durable_write(score_marker, encoded(dict(cell=key, binding=opts.binding_sha, index=opts.score_index_sha)), exclusive=True)
            process = subprocess.Popen(command, env=env, start_new_session=True, pass_fds=(lease.fileno(),),
                                       preexec_fn=lambda: _tie_to_parent(parent))
            status = watchdog(process, max(0., reservation - (monotonic() - began)))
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
            clock.settle(key, reservation, monotonic() - began)
            if (directory / "inflight.json").exists():
                quarantine(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("seed", type=int)
    parser.add_argument("order", choices=("default", "reverse"))
    parser.add_argument("fp_rate", type=float)
    parser.add_argument("manifest_binding_path")
    parser.add_argument("--detector", choices=("trivalent", "closed_world"), default="trivalent")
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--stop-after", type=int, choices=range(1, 13))
    parser.add_argument("--score-index")
    parser.add_argument("--score-index-sha")
    supervise(parser.parse_args())
