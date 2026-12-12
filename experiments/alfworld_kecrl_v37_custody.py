"""Stage 1 v3.7 binding to the prepared, independently replayed roster."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments.alfworld_kecrl_v1_evaluator import verify_freeze
from experiments.alfworld_kecrl_v3_engine import _case, _contract
from experiments.alfworld_kecrl_v3_production import CHECKPOINTS, HASH, ROOT, cell_key, cells, local_path, pinned_json, recipe_from, validate_slots
from experiments.alfworld_kecrl_v3_supervisor import OWNERSHIP
from experiments.alfworld_kecrl_v36_custody import BINDINGS, _stage1_rows, landlock, runtime_imports
from experiments.alfworld_kecrl_v37_stage1_recipes import PARENT_SHA, PREPARED, ROSTER_SHA, rank, roster
from experiments.alfworld_kecrl_v37_surface import CONTROLS, SURFACES, cost_bound
from experiments.alfworld_kecrl_planner_v1 import category
from experiments.alfworld_kecrl_v1_gates import OpenProbePlan
from src.environments.alfworld_kecrl_adapter_v3 import INSTALL, encoded


FREEZE = ROOT / "configs/alfworld_kecrl_v1_formal_freeze_v37_2026-12-12.json"
CONTROL = CHECKPOINTS / "v37-supervision"
RUNS = CHECKPOINTS / "v37-runs"
STAGE1_SEAL = CONTROL / "stage1-seal.json"
FINAL_RELEASE = Path("results/alfworld-kecrl-v1/v37-custody/final-manifest.json")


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
        if any(token in normalized for token in ("final_test", "valid_unseen", "final_manifest", "v36_custody", "v37_custody")):
            raise PermissionError("Stage 1 binding must not contain any final-test reference")


def run_directory(cell):
    return ROOT / RUNS / sha256(cell.encode()).hexdigest()


def stripped_slots(slots, *, merge=False):
    return {task: dict(training=slot["training"], qualification=slot["qualification"], reuse=slot["reuse"],
                       probe=[*slot["probe"], *slot["surface_probe"]] if merge else slot["probe"])
            for task, slot in slots.items()}


def validate_prepared(config, prepared):
    from experiments.alfworld_kecrl_v3_workers import split_for

    _reject_final(prepared)
    protocol = config["protocol"]
    if (prepared["schema"] != "alfworld-v37-prepared-stage1-inputs" or prepared["status"] != "prepared_not_authorized"
            or prepared["roster_sha256"] != ROSTER_SHA or prepared["parent_freeze_sha256"] != PARENT_SHA
            or set(prepared["seeds"]) != {str(seed) for seed in protocol["seeds"]}):
        raise PermissionError("prepared data differs from the sealed path roster or seed set")
    source = roster()
    split = split_for(protocol)
    runs = {}
    totals = Counter()
    for seed, payload in prepared["seeds"].items():
        slots = {}
        counts = Counter()
        used = set()
        independent = {kind: set() for kind in SURFACES}
        acquisition = {row["game"]: row["sha256"] for entry in source[seed].values()
                       for row in entry["acquisition_candidate_paths"]}
        for task, slot in payload.items():
            if set(slot) != {"training", "qualification", "reuse", "probe", "surface_probe"}:
                raise PermissionError("unexpected Stage 1 channel")
            games = [row["game"] for row in (*slot["training"], *slot["reuse"])]
            if (len(slot["training"]) != 6 or len(slot["reuse"]) != 2 or len(set(games)) != len(games)
                    or games != sorted(games, key=lambda game: rank(seed, game)) or used.intersection(games)):
                raise PermissionError("development training and reuse scenes must be disjoint and rank-paired")
            used.update(games)
            expected = [(row["game"], row["sha256"]) for row in source[seed][task]["qualification_paths"]]
            if not slot["qualification"] or any([(row["game"], row["sha256"]) for row in group] != expected
                                                 for group in slot["qualification"].values()):
                raise PermissionError("each task must share the same three native qualification scenes")
            for family, group in slot["qualification"].items():
                recipes = [recipe_from(row["recipe"], family) for row in group]
                contract = _contract("custody-recipe-audit", recipes[0], 0).implementation_contract
                if any(len(recipe.prefix) >= protocol["budget"]["max_episode_steps"]
                       or not _case(row["game"], recipe).matches(contract) for row, recipe in zip(group, recipes, strict=True)):
                    raise PermissionError("qualification rows do not share the frozen implementation contract")
            counts["qualification_paths"] += len(expected)
            counts["qualification_replays"] += sum(map(len, slot["qualification"].values()))
            if [(row["game"], row["sha256"], row["floorplan"]) for row in slot["probe"]] != [
                    (row["game"], row["sha256"], row["floorplan"]) for row in source[seed][task]["acquisition_candidate_paths"]]:
                raise PermissionError("thermal probes must keep the exact sealed roster order and bytes")
            counts["heat_cool_paths"] += len(slot["probe"])
            probes = [{key: row[key] for key in ("game", "sha256", "prefix", "object_id", "appliance", "action")}
                      for row in slot["probe"]]
            for row in slot["probe"]:
                plan = OpenProbePlan(row["game"], tuple(row["prefix"]), row["object_id"], row["appliance"], row["action"])
                expected_action = {"H": "heat", "C": "cool"}.get(task[0])
                if (not HASH.fullmatch(row["rehearsal_sha256"]) or row["rehearsal_steps"] != plan.maximum_cost
                        or row["action"] != expected_action):
                    raise PermissionError("thermal recipe rehearsal is incomplete or from another mechanism")
            witnesses = []
            if slot["surface_probe"] != sorted(slot["surface_probe"], key=lambda row: rank(seed, row["game"])):
                raise PermissionError("fixed-surface rows differ from the preregistered ordering")
            for row in slot["surface_probe"]:
                floor = split.validate(row["game"], "knowledge_acquisition")
                kind = category(row["surface"])
                if (kind != {"P0": "countertop", "P1": "sidetable"}.get(task)
                        or category(row["control"]) not in CONTROLS or floor != row["floorplan"]
                        or floor in independent[kind] or row["action"] != "move" or acquisition.get(row["game"]) != row["sha256"]
                        or not HASH.fullmatch(row["rehearsal_sha256"]) or row["rehearsal_steps"] != cost_bound(row)):
                    raise PermissionError("surface probe mixed class or duplicated an independent floor")
                independent[kind].add(floor)
                witnesses.append({key: row[key] for key in ("game", "sha256", "prefix", "object_id", "surface", "control", "action")})
            if sum(map(cost_bound, witnesses)) > protocol["budget"]["per_position"]["probe"]:
                raise PermissionError("bound surface rehearsals exceed the per-slot probe budget")
            counts["fixed_surface_witnesses"] += len(witnesses)
            slots[task] = {**slot, "probe": probes, "surface_probe": witnesses}
        if (counts["qualification_paths"], counts["heat_cool_paths"]) != (36, 52) or any(not floors for floors in independent.values()):
            raise PermissionError("insufficient native rehearsal or independent scope coverage")
        totals.update(counts)
        _stage1_rows(stripped_slots(slots))
        for order in protocol["orders"]:
            validate_slots(protocol, stripped_slots(slots, merge=True), order, False)
        for axis in config["matrix"]:
            key = cell_key(axis["method"], int(seed), axis["order"], axis["fp_rate"], axis["detector"])
            runs[key] = slots
    if set(runs) != cells(config):
        raise PermissionError("incomplete preparation matrix")
    if totals != prepared["counts"]:
        raise PermissionError("prepared rehearsal totals do not match the independently checked rows")
    return runs


def stage1_binding(path, binding_sha, freeze_sha):
    config = verify_freeze(FREEZE, freeze_sha)
    _reject_final(str(path))
    binding = pinned_json(local_path(path, BINDINGS), binding_sha)
    _reject_final(binding)
    if (set(binding) != {"schema", "status", "freeze_sha256", "prepared_sha256", "runs"}
            or binding["schema"] != "alfworld-v37-stage1-binding" or binding["status"] != "authorized"
            or binding["freeze_sha256"] != freeze_sha or binding["prepared_sha256"] != config["prepared_inputs_sha256"]):
        raise PermissionError("unbound or invalid Stage 1 authorization")
    prepared_path = local_path(PREPARED, BINDINGS)
    if prepared_path.stat().st_mode & 0o222:
        raise PermissionError("prepared Stage 1 inputs must be read-only")
    prepared = pinned_json(prepared_path, binding["prepared_sha256"])
    if validate_prepared(config, prepared) != binding["runs"]:
        raise PermissionError("central authorization must use the exact paired prepared inputs")
    return config, binding


def require_unreleased():
    if local_path(FINAL_RELEASE, BINDINGS).exists():
        raise PermissionError("Stage 1 cannot start after the final manifest has been released")


def stage2_permit(path, permit_sha, freeze_sha, binding_sha, seal_sha):
    permit = pinned_json(local_path(path, BINDINGS), permit_sha)
    if (set(permit) != {"schema", "status", "freeze_sha256", "stage1_binding_sha256", "stage1_seal_sha256", "final_manifest"}
            or permit["schema"] != "alfworld-v37-stage2-permit" or permit["status"] != "authorized"
            or permit["freeze_sha256"] != freeze_sha or permit["stage1_binding_sha256"] != binding_sha
            or permit["stage1_seal_sha256"] != seal_sha or not isinstance(seal_sha, str) or not HASH.fullmatch(seal_sha)):
        raise PermissionError("Stage 2 requires an exact v3.7 Stage 1 permit")
    reference = permit["final_manifest"]
    if (type(reference) is not dict or set(reference) != {"path", "sha256"} or reference["path"] != str(FINAL_RELEASE)
            or not isinstance(reference["sha256"], str) or not HASH.fullmatch(reference["sha256"])):
        raise PermissionError("Stage 2 release is not bound")
    return reference


def isolate(stage, directory, scratch, *, gpu=None):
    corpus = INSTALL / "data/json_2.1.1"
    sources = [ROOT / part for part in ("src", "experiments", "configs", "scripts", "tests")]
    systems = [Path(path) for path in ("/usr", "/etc", "/proc", "/sys", "/dev/urandom", "/dev/random", "/dev/shm")]
    bookkeeping = [path for path in (ROOT / CONTROL, ROOT / RUNS, ROOT / OWNERSHIP) if path.is_dir()]
    readable = [*sources, *systems, INSTALL / ".venv", *bookkeeping]
    writable = [scratch, Path("/dev/null")]
    if stage == "score":
        readable += [corpus / "valid_unseen", local_path(FINAL_RELEASE, BINDINGS)]
    elif stage == "train" and gpu is not None:
        readable += [corpus / "train"]
        writable += [directory, INSTALL / "cache", Path("/dev/shm")]
        devices = [gpu, *(Path("/dev") / name for name in ("nvidiactl", "nvidia-uvm", "nvidia-uvm-tools"))]
        writable += [path for path in devices if path.exists()]
    else:
        raise PermissionError("inadmissible v3.7 custody context")
    runtime_imports(scratch)
    landlock(readable, writable)
