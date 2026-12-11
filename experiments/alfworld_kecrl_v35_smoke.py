"""Paired, development-only production-interface smoke."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from experiments.alfworld_kecrl_v1_evaluator import digest
from experiments.alfworld_kecrl_v1_smoke import PROBE_GAME, PROBE_PREFIX, SMOKE_GAME
from experiments.alfworld_kecrl_v3_checkpoint import durable_write
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, METHODS, PARENT, audit_training, run_training
from src.environments.alfworld_kecrl_adapter_v3 import encoded


def development_binding(protocol):
    root = Path(protocol["corpus"]["root"])
    pick, heat = [dict(game=game, sha256=digest(root / game)) for game in (SMOKE_GAME, PROBE_GAME)]
    probe = dict(**heat, prefix=list(PROBE_PREFIX), object_id="apple 3", appliance="microwave 1", action="heat")
    return {"P0": dict(training=[pick], qualification={}, probe=[], reuse=[pick]),
            "H0": dict(training=[heat], qualification={}, probe=[probe], reuse=[heat])}


def smoke(protocol, seed, device, directory):
    slots = development_binding(protocol)
    pin = sha256(encoded(slots)).hexdigest()
    configs = [(method, order, rate, "trivalent") for method in METHODS for order in protocol["orders"] for rate in (0., .20)]
    configs += [("Full", order, rate, "closed_world") for order in protocol["orders"] for rate in (0., .20)]
    runs = []
    for index, (method, order, rate, detector) in enumerate(configs):
        settings = dict(detector=detector, binding_sha=pin, freeze_sha=digest(PARENT), device=device,
                        directory=directory / str(index), workers=2, development_limit=200)
        if method == "Full" and order == "reverse" and rate == .20 and detector == "closed_world":
            partial = run_training(protocol, method, seed, order, rate, slots, **settings, stop_after=1)
            if partial["sealed"] or partial["audit"]["slots"] != 1:
                raise RuntimeError("boundary stop did not occur")
        result = run_training(protocol, method, seed, order, rate, slots, **settings)
        print(result["cell"], result["audit"], flush=True)
        runs.append(result)
    return dict(status="development_interface_only", slots=slots, runs=runs)


def audit_smoke(payload, protocol):
    outputs = [dict(cell=run["cell"], **audit_training(run, protocol, payload["slots"])) for run in payload["runs"]]
    if len(outputs) != 36 or len({row["cell"] for row in outputs}) != 36:
        raise PermissionError("incomplete or duplicate smoke matrix")
    return outputs


if __name__ == "__main__":
    import torch
    from experiments.alfworld_kecrl_skills_v1 import compute_device

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--audit", type=Path)
    options = parser.parse_args()
    protocol = json.loads(PARENT.read_bytes())["protocol"]
    torch.set_num_threads(1)
    if options.audit:
        print(json.dumps(audit_smoke(json.loads(options.audit.read_bytes()), protocol), indent=2))
    else:
        path = Path("results/alfworld-kecrl-v1/phase35-smoke-2026-12-12.json")
        if path.exists():
            raise FileExistsError(path)
        result = smoke(protocol, options.seed, compute_device("gpu1"), CHECKPOINTS / "phase35-smoke-2026-12-12")
        durable_write(path, encoded(result), exclusive=True)
