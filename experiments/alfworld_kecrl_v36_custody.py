"""Versioned two-stage binding and kernel-enforced payload separation."""

import ctypes
from hashlib import sha256
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

from experiments.alfworld_kecrl_v1_evaluator import verify_freeze
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, GPU1, HASH, ROOT, cell_key, cells, local_path, pinned_json, validate_slots
from src.environments.alfworld_kecrl_adapter_v3 import INSTALL, encoded


FREEZE = ROOT / "configs/alfworld_kecrl_v1_formal_freeze_v36_2026-12-12.json"
CONTROL = CHECKPOINTS / "v36-supervision"
RUNS = CHECKPOINTS / "v36-runs"
STAGE1_SEAL = CONTROL / "stage1-seal.json"
FINAL_RELEASE = Path("results/alfworld-kecrl-v1/v36-custody/final-manifest.json")
BINDINGS = ("configs", "results/alfworld-kecrl-v1")
READ = (1 << 0) | (1 << 2) | (1 << 3)
WRITE = (1 << 15) - 1
FILE = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 14)


def run_directory(cell):
    return ROOT / RUNS / sha256(cell.encode()).hexdigest()


def _reject_final(value):
    if isinstance(value, dict):
        for key, entry in value.items():
            _reject_final(key)
            _reject_final(entry)
    elif isinstance(value, list):
        for entry in value:
            _reject_final(entry)
    elif isinstance(value, str):
        normalized = value.lower().replace("-", "_")
        if any(token in normalized for token in ("final_test", "valid_unseen", "final_manifest", "v36_custody")):
            raise PermissionError("Stage 1 binding must not contain any final-test reference")


def _stage1_rows(slots):
    def check(row, fields):
        if (type(row) is not dict or set(row) != {"game", "sha256", *fields} or type(row["game"]) is not str
                or type(row["sha256"]) is not str or not HASH.fullmatch(row["sha256"])):
            raise PermissionError("Stage 1 contains an untyped row or unexpected payload")

    for slot in slots.values():
        for channel in ("training", "reuse"):
            for row in slot[channel]:
                check(row, ())
        for row in slot["probe"]:
            check(row, ("prefix", "object_id", "appliance", "action"))
        for group in slot["qualification"].values():
            for row in group:
                check(row, ("recipe",))
                if type(row["recipe"]) is not dict or set(row["recipe"]) != {
                    "prefix", "start", "hold", "target", "bindings", "scope", "command"
                }:
                    raise PermissionError("Stage 1 qualification recipe has unexpected payload")


def stage1_binding(path, binding_sha, freeze_sha):
    config = verify_freeze(FREEZE, freeze_sha)
    _reject_final(str(path))
    binding = pinned_json(local_path(path, BINDINGS), binding_sha)
    _reject_final(binding)
    if (set(binding) != {"schema", "status", "freeze_sha256", "runs"}
            or binding["schema"] != "alfworld-v36-stage1-binding" or binding["status"] != "authorized"
            or binding["freeze_sha256"] != freeze_sha or set(binding["runs"]) != cells(config)):
        raise PermissionError("unbound or invalid Stage 1 authorization")
    protocol = config["protocol"]
    paired = {}
    for axis in config["matrix"]:
        for seed in protocol["seeds"]:
            key = cell_key(axis["method"], seed, axis["order"], axis["fp_rate"], axis["detector"])
            slots = binding["runs"][key]
            fingerprint = sha256(encoded(slots)).hexdigest()
            if paired.setdefault(seed, fingerprint) != fingerprint:
                raise PermissionError("unpaired Stage 1 bindings")
            _stage1_rows(slots)
            validate_slots(protocol, slots, axis["order"], False)
    return config, binding


def require_unreleased():
    release = local_path(FINAL_RELEASE, BINDINGS)
    if release.exists():
        raise PermissionError("Stage 1 cannot start after the final manifest has been released")


def stage2_permit(path, permit_sha, freeze_sha, binding_sha, seal_sha):
    permit = pinned_json(local_path(path, BINDINGS), permit_sha)
    if (set(permit) != {"schema", "status", "freeze_sha256", "stage1_binding_sha256", "stage1_seal_sha256", "final_manifest"}
            or permit["schema"] != "alfworld-v36-stage2-permit" or permit["status"] != "authorized"
            or permit["freeze_sha256"] != freeze_sha or permit["stage1_binding_sha256"] != binding_sha
            or permit["stage1_seal_sha256"] != seal_sha or not isinstance(seal_sha, str) or not HASH.fullmatch(seal_sha)):
        raise PermissionError("Stage 2 requires a central permit for this exact Stage 1 seal")
    reference = permit["final_manifest"]
    if (type(reference) is not dict or set(reference) != {"path", "sha256"} or reference["path"] != str(FINAL_RELEASE)
            or not isinstance(reference["sha256"], str) or not HASH.fullmatch(reference["sha256"])):
        raise PermissionError("Stage 2 final release is not independently pinned")
    return reference


def landlock(readable, writable=()):
    """Do not fall back to application-only policy on an unsupported kernel."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("v3.6 requires Linux x86_64 Landlock")
    libc = ctypes.CDLL(None, use_errno=True)
    abi = libc.syscall(444, 0, 0, 1)
    if abi < 3:
        raise RuntimeError("Landlock ABI >= 3 required")

    def checked(result):
        if result == -1:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        return result

    class Rule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int)]

    # Handle only the ABI fields actually supported by the running kernel.
    fields = [WRITE, 3] if abi >= 4 else [WRITE]
    attributes = (ctypes.c_uint64 * len(fields))(*fields)
    ruleset = checked(libc.syscall(444, ctypes.byref(attributes), ctypes.sizeof(attributes), 0))
    try:
        for paths, rights in ((readable, READ), (writable, WRITE)):
            for item in paths:
                path = Path(item)
                descriptor = os.open(path, os.O_PATH | os.O_CLOEXEC)
                try:
                    rule = Rule(rights if path.is_dir() else rights & FILE, descriptor)
                    checked(libc.syscall(445, ruleset, 1, ctypes.byref(rule), 0))
                finally:
                    os.close(descriptor)
        checked(libc.prctl(38, 1, 0, 0, 0))
        checked(libc.syscall(446, ruleset, 0))
    finally:
        os.close(ruleset)


def gpu_node():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU1:
        raise PermissionError("only the selected GPU1 UUID may be visible")
    query = subprocess.check_output(["nvidia-smi", "-i", GPU1, "-q"], text=True)
    match = re.search(r"^\s*Minor Number\s*:\s*(\d+)\s*$", query, re.MULTILINE)
    if match is None:
        raise RuntimeError("could not identify the device node for GPU1")
    return Path("/dev") / f"nvidia{match[1]}"


def isolate(stage, directory, scratch, *, gpu=None):
    if stage not in {"train", "score", "smoke"}:
        raise ValueError("unknown custody stage")
    corpus = INSTALL / "data/json_2.1.1"
    sources = [ROOT / part for part in ("src", "experiments", "configs", "scripts", "tests")]
    systems = [Path(path) for path in ("/usr", "/etc", "/proc", "/sys", "/dev/urandom", "/dev/random", "/dev/shm")]
    from experiments.alfworld_kecrl_v3_supervisor import OWNERSHIP

    readable = [*sources, *systems, INSTALL / ".venv", ROOT / CONTROL, ROOT / RUNS, ROOT / OWNERSHIP]
    writable = [scratch, Path("/dev/null")]
    if stage == "score":
        readable += [corpus / "valid_unseen", local_path(FINAL_RELEASE, BINDINGS)]
    else:
        cache = INSTALL / "cache"
        readable += [corpus / "train"]
        writable += [directory, cache, Path("/dev/shm")]
        if gpu is None:
            raise RuntimeError("GPU1 node must be resolved before sandboxing")
        devices = [gpu, *(Path("/dev") / name for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"))]
        writable += [path for path in devices if path.exists()]
        if stage == "smoke":
            readable += [ROOT / "results/alfworld-kecrl-v1/phase3-cases-v2-2026-12-12-through-12.json",
                         ROOT / CHECKPOINTS / "phase3-cases-v2-2026-12-12"]
    runtime_imports(scratch)
    landlock(readable, writable)


def runtime_imports(scratch):
    # Spawned Python must find the two package roots without listing the unrestricted project root.
    namespace = scratch / "python-imports"
    namespace.mkdir(exist_ok=True)
    for package in ("experiments", "src"):
        link = namespace / package
        target = ROOT / package
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)
        if os.readlink(link) != str(target):
            raise PermissionError("worker package namespace changed")
    sys.path.insert(0, str(namespace))
    os.environ["PYTHONPATH"] = str(namespace)
