"""Independent CPU execution authorization, seals and filesystem custody."""

from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

from experiments.alfworld_kecrl_v3_production import ROOT, cell_key, local_path, pinned_json
from experiments.alfworld_kecrl_v37_custody import _reject_final
from src.environments.alfworld_kecrl_adapter_v3 import INSTALL, encoded


FREEZE = ROOT / "configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json"
OUTPUT = ROOT / "checkpoints/alfworld-kecrl-v1/v4-cpu"
CPU_RUNTIME = ROOT / "cache/alfworld-v4-torch/runtime"
CPU_ENV = dict(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0")
CELL_SECONDS, MATRIX_SECONDS = 4800, 576000


def cpu_only(workers):
    if workers != 1 or any(os.environ.get(key) != value for key, value in CPU_ENV.items()):
        raise PermissionError("execution requires one CPU worker and the pinned process environment")
    import torch
    if torch.__version__ != "2.6.0+cpu" or torch.version.cuda is not None:
        raise PermissionError("the pinned CPU-only PyTorch wheel is mandatory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def readonly(path, expected):
    if path.is_symlink() or path.stat().st_mode & 0o222:
        raise PermissionError("a sealed file must be read-only and must not be a symlink")
    return pinned_json(path, expected)


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the inode read-only before the atomic name becomes visible.
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(encoded(value))
        stream.flush()
        os.fchmod(stream.fileno(), 0o444)
        os.fsync(stream.fileno())
        os.link(stream.name, path)
    from experiments.alfworld_kecrl_v3_checkpoint import _sync
    _sync(path.parent)
    return sha(path)


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise PermissionError("lock cannot be a symlink")
    descriptor = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(descriptor)


def matrix(pins, seeds):
    keys = [cell_key(row["method"], seed, row["order"], row["fp_rate"], row["detector"])
            for row in pins["matrix"] for seed in seeds]
    if len(keys) != 115 or len(set(keys)) != 115:
        raise PermissionError("incorrect 115-cell scientific matrix")
    return keys


def shard(keys, n, k):
    if type(n) is not int or type(k) is not int or not 1 <= n <= 32 or not 0 <= k < n:
        raise ValueError("static shard index must be in [0, N), N ≤ 32")
    return keys[k::n]


def release(freeze_sha, binding_path, binding_sha):
    freeze = readonly(FREEZE, freeze_sha)
    if freeze["schema"] != "alfworld-v4-cpu-freeze":
        raise PermissionError("unexpected candidate freeze")
    for path, pin in freeze["dependencies"].items():
        if sha(local_path(path, ("configs", "experiments", "src", "tests", "scripts", "results/alfworld-kecrl-v1",
                                 "cache/alfworld-v4-torch"))) != pin:
            raise PermissionError("frozen dependency SHA changed")
    _reject_final(str(binding_path))
    signed = readonly(local_path(binding_path, ("configs",)), binding_sha)
    _reject_final(signed)
    if signed != dict(schema="alfworld-v4-stage1-authorization", status="authorized", freeze_sha256=freeze_sha,
                      parent_binding_sha256=freeze["parent_binding_sha256"], cells=freeze["cells"]):
        raise PermissionError("central Stage 1 authorization does not match the frozen matrix")
    return freeze


def scope(freeze_sha, binding_sha):
    return dict(freeze_sha256=freeze_sha, binding_sha256=binding_sha, device="cpu", workers=1, threads=1)


def preparation_barrier(root, seeds, identity):
    seal = root / "prepare-seal.json"
    if not seal.is_file():
        raise PermissionError("all five seeds must finish the preparation barrier before training")
    index = readonly(seal, sha(seal))
    if index["identity"] != identity or set(index["seeds"]) != set(map(str, seeds)):
        raise PermissionError("invalid five-seed preparation barrier")
    return index["seeds"]


def prepared_science_sha(payload):
    return sha256(encoded({name: payload[name] for name in ("seed", "plan", "records")})).hexdigest()


def check_prepared(payload, seed, identity, science_sha):
    if payload["seed"] != seed or payload["identity"] != identity:
        raise PermissionError("preparation seed or identity changed")
    if science_sha is not None and prepared_science_sha(payload) != science_sha:
        raise PermissionError("public preparation differs from the frozen seed payload")
    return payload


def group_seal(root, stage, keys, n, identity, *, upstream=None):
    if stage not in {"train", "score"}:
        raise ValueError("unknown stage")
    marker_root = root / stage
    published = {}
    started, ended = [], []
    for index in range(n):
        marker = marker_root / f"shard-{n}-{index}.json"
        receipt = readonly(marker, sha(marker))
        if (receipt["identity"] != identity or receipt["assigned"] != shard(keys, n, index)
                or set(receipt["cells"]) != set(receipt["assigned"]) or receipt["exit_code"] != 0):
            raise PermissionError("static shard receipt has missing or foreign cells")
        started.append(receipt["started"])
        ended.append(receipt["ended"])
        for cell, entry in receipt["cells"].items():
            path = marker_root / cell / "seal.json"
            sealed = readonly(path, entry["sha256"])
            if (sealed["identity"] != identity or sealed["stage"] != stage or sealed["payload"]["cell"] != cell
                    or cell in published or not 0 <= entry["seconds"] <= CELL_SECONDS):
                raise PermissionError("cell seal does not match its shard or wall-clock budget")
            published[cell] = entry
    paid = sum(row["seconds"] for row in published.values())
    if upstream is not None:
        paid += upstream["matrix_elapsed_sum_seconds"]
        if any(row["seconds"] + upstream["cells"][cell]["seconds"] > CELL_SECONDS for cell, row in published.items()):
            raise PermissionError("combined cell wall time exceeds 4800 s")
    if set(published) != set(keys) or paid > MATRIX_SECONDS:
        raise PermissionError("incomplete matrix or summed wall time exceeded")
    if stage == "score" and upstream is None:
        raise PermissionError("terminal seal must bind the audited Stage 1 seal")
    result = dict(schema=f"alfworld-v4-stage{1 if stage == 'train' else 2}-seal", identity=identity,
                  num_shards=n, cells=published, matrix_elapsed_sum_seconds=paid,
                  concurrent_span_seconds=max(ended) - min(started),
                  clock="sum of per-cell Stage 1 and Stage 2 elapsed seconds; concurrent span is per stage")
    if upstream is not None:
        result["stage1_seal_sha256"] = identity["stage1_seal_sha256"]
    return publish(root / f"stage{1 if stage == 'train' else 2}-seal.json", result)


def verify_stage2(root, identity, keys, seal_sha, permit_path, permit_sha):
    upstream = readonly(root / "stage1-seal.json", seal_sha)
    if (upstream["schema"] != "alfworld-v4-stage1-seal" or upstream["identity"] != identity
            or set(upstream["cells"]) != set(keys) or upstream["matrix_elapsed_sum_seconds"] > MATRIX_SECONDS):
        raise PermissionError("unrelated Stage 1 seal")
    for cell, reference in upstream["cells"].items():
        path = root / "train" / cell / "seal.json"
        if path.is_symlink() or path.stat().st_mode & 0o222 or sha(path) != reference["sha256"]:
            raise PermissionError("Stage 1 cell SHA changed before terminal release")
    permit = readonly(permit_path, permit_sha)
    expected = dict(schema="alfworld-v4-stage2-permit", status="authorized", **identity, stage1_seal_sha256=seal_sha)
    if {key: value for key, value in permit.items() if key not in {"manifest", "manifest_sha256"}} != expected:
        raise PermissionError("Stage 2 requires an independently pinned Stage 1 seal and permit")
    manifest = local_path(permit["manifest"], ("configs", "results/alfworld-kecrl-v1"))
    if manifest.is_symlink() or manifest.stat().st_mode & 0o222 or sha(manifest) != permit["manifest_sha256"]:
        raise PermissionError("released manifest differs from the independent permit SHA")
    return upstream, manifest, permit["manifest_sha256"]


def score_sandbox(scratch, readable, corpus_tree=None):
    from experiments.alfworld_kecrl_v36_custody import landlock, runtime_imports
    import tempfile
    scratch.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    tempfile.tempdir = str(scratch)
    runtime_imports(scratch)
    allowed = [*(ROOT / name for name in ("src", "experiments")), INSTALL / ".venv", CPU_RUNTIME,
               Path("/usr"), Path("/proc"), Path("/etc"), Path("/dev/urandom"), Path("/dev/random"), *readable]
    if corpus_tree is not None:
        allowed.append(corpus_tree)
    landlock(allowed, [scratch, Path("/dev/null"), Path("/dev/shm")])
