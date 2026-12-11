"""Build the locked design without opening any ALFWorld game payload."""

import json
from pathlib import Path

from experiments.alfworld_kecrl_v1_evaluator import DRAFT, digest


LOCK = "configs/alfworld_kecrl_v1_phase2_requirements.lock"
CODE = (
    "src/environments/alfworld_kecrl_adapter_v1.py",
    "experiments/alfworld_kecrl_planner_v1.py", "experiments/alfworld_kecrl_skills_v1.py",
    "experiments/alfworld_kecrl_baselines_v1.py", "experiments/alfworld_kecrl_v1_engine.py",
    "experiments/alfworld_kecrl_v1_gates.py", "experiments/alfworld_kecrl_v1_smoke.py",
    "experiments/alfworld_kecrl_v1_evaluator.py", "experiments/alfworld_kecrl_v1_freeze.py",
    "tests/test_alfworld_kecrl_v1.py",
)
BOUND_SHARED = (
    "src/knowledge/contracts.py", "src/knowledge/evidence_v2.py", "src/knowledge/evolution_v2.py",
    "src/knowledge/evolution.py", "src/knowledge/statistics_v2.py", "src/skills/contracts.py", "src/skills/models.py",
    "scripts/with_storage.sh", "scripts/storage_env.sh",
)


def design(protocol):
    protocol["protocol_id"] = "alfworld-kecrl-v1-formal-design-2026-12-12"
    protocol["status"] = "locked_design_not_authorized_for_execution"
    corpus = protocol["corpus"]
    floors = corpus["floorplans"]
    acquisition = {6, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 26, 30}
    floors["knowledge_acquisition"] = sorted(acquisition)
    floors["development"] = sorted(set(floors["development"]) - acquisition)
    floors["qualification"] = sorted(set(floors["qualification"]) - {309} | {320, 323})
    corpus["excluded_smoke_games"] += [
        "train/pick_and_place_simple-CellPhone-None-Desk-305/trial_T20190907_230951_698317/game.tw-pddl",
        "train/pick_and_place_simple-Pencil-None-Desk-309/trial_T20190909_021158_861942/game.tw-pddl",
    ]
    corpus["excluded_calibration_floorplans"] = [1, 4, 7, 309]
    protocol["budget"]["final_reserved_reuse_steps"] = 7200
    cells = [dict(method=method, order=order, fp_rate=0, detector="trivalent")
             for order in protocol["orders"] for method in protocol["methods"]]
    cells += [dict(method="Full", order="default", fp_rate=rate, detector=detector)
              for rate in protocol["noise"]["fp_rates"] for detector in ("trivalent", "closed_world")
              if rate or detector == "closed_world"]
    if len(cells) != protocol["budget"]["matrix_cells"]:
        raise ValueError("matrix expansion differs from the locked total")
    return protocol, cells


def build():
    protocol, cells = design(json.loads(DRAFT.read_text()))
    lock = Path(LOCK).read_text().splitlines()
    if "torch==2.6.0+cu124" not in lock:
        raise RuntimeError("the pinned CUDA runtime is missing")
    return {
        "schema": "alfworld-kecrl-v1-formal-freeze.v1",
        "execution_status": "blocked_no_final_manifest",
        "protocol": protocol,
        "matrix": cells,
        "final_manifest": None,
        "runtime": {"python": "3.12.3", "torch": "2.6.0+cu124",
                    "allowed_gpu_uuid": "GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff", "cuda_visible_devices_uses_uuid": True},
        "release_gates": [
            "Bind independent final and qualification path manifests without training-side final access.",
            "Verify production runner over all 12 positions and activate the paired detector-only noise view.",
            "Validate native scope-matched qualification across all skill families and the scoped probe collection design.",
            "Validate audit of sealed snapshot rollout and issue a separately versioned execution authorization.",
        ],
        "dependency_sha256": {str(path): digest(path) for path in (DRAFT, LOCK, *CODE, *BOUND_SHARED)},
    }


if __name__ == "__main__":
    print(json.dumps(build(), indent=2, ensure_ascii=False))
