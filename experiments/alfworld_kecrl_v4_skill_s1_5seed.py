"""Five-seed CPU supplement for S1, with immutable paired public inputs."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import multiprocessing
from pathlib import Path
from time import monotonic

import torch

from experiments.alfworld_kecrl_v3_production import ROOT, game_path, local_path
from experiments.alfworld_kecrl_v3_workers import split_for
from experiments.alfworld_kecrl_v4_custody import cpu_only, prepared_science_sha, publish, readonly, sha
from experiments.alfworld_kecrl_v4_driver import BoundSkills, CONFIG, Example, check_ledger, qualify_cases, sandbox
from experiments.alfworld_kecrl_v4_formal import decode_example, encode_example
from experiments.alfworld_kecrl_v4_skill_efficiency_probe import GRID, POLICIES, STREAM, training_pool
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger


SEEDS = tuple(range(2026121101, 2026121106))
CPU_WORKERS = 20
OUT = ROOT / "logs/alfworld-kecrl-v1/v4-skill-s1-5seed"
SOURCE = ROOT / "logs/alfworld-kecrl-v1/v4-skill-probe/native/s1-scenes.json"
FREEZE = ROOT / "configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json"
PREPARED = ROOT / "results/alfworld-kecrl-v1/v4-cpu-preparation-check/prepared"
HISTORICAL = ROOT / "checkpoints/alfworld-kecrl-v1/v4-cpu"
PINS = {
    FREEZE: "63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924",
    ROOT / "configs/alfworld_kecrl_v4_stage1_binding.json": "7d1e81c246db15aad6356989c1389d594968866139ab7f05f93fa6db4fb8bd4f",
    ROOT / "configs/alfworld_kecrl_v4_stage2_permit.json": "e8572cb39af781a8f943077d8049b4393d7ce31a3c1c0fd3d364179514f72bb3",
    HISTORICAL / "stage1-seal.json": "a80a99aa7ec5d261e3630bb5d27f89905113062c7a7bf2694bb4ecaced6007dd",
    HISTORICAL / "stage2-seal.json": "1c9299df2a88fecf7ae070bff0bdb76abba9c032415ce610711d37e826d9a072",
}


@dataclass(frozen=True)
class Trial:
    position: int
    spi: tuple
    key: object
    train: Example
    lesson: object
    qualification: tuple
    query: tuple


def sha_record(paths):
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def historical_pins():
    """Audit archived seals by SHA, without opening a held-out manifest or scene."""
    freeze = readonly(FREEZE, PINS[FREEZE])
    found = sha_record(PINS)
    if found != {str(p.relative_to(ROOT)): v for p, v in PINS.items()}:
        raise PermissionError("v4 release pins changed")
    dependencies = sha_record(ROOT / name for name in freeze["dependencies"])
    if dependencies != freeze["dependencies"]:
        raise PermissionError("v4 frozen dependency changed")
    found.update(dependencies)
    for stage, index in (("train", 1), ("score", 2)):
        root = HISTORICAL / stage
        seal_path = HISTORICAL / f"stage{index}-seal.json"
        seal = readonly(seal_path, PINS[seal_path])
        if set(seal["cells"]) != set(freeze["cells"]) or seal["num_shards"] != 20:
            raise PermissionError("v4 archive differs from the frozen 115-cell matrix")
        for cell, ref in seal["cells"].items():
            path = root / cell / "seal.json"
            pin = sha(path)
            if path.stat().st_mode & 0o222 or pin != ref["sha256"]:
                raise PermissionError("archived cell bytes changed")
            found[str(path.relative_to(ROOT))] = pin
        for shard in range(20):
            path = root / f"shard-20-{shard}.json"
            pin = sha(path)
            receipt = readonly(path, pin)
            assigned = freeze["cells"][shard::20]
            if (receipt["assigned"] != assigned or receipt["exit_code"] != 0
                    or receipt["cells"] != {cell: seal["cells"][cell] for cell in assigned}):
                raise PermissionError("archived shard receipt differs from its index")
            found[str(path.relative_to(ROOT))] = pin
    prepare = HISTORICAL / "prepare-seal.json"
    prepared = readonly(prepare, sha(prepare))
    found.update(sha_record([prepare, HISTORICAL / "wall-clock.json",
                             ROOT / "docs/evidence/alfworld-v4-final-summary-2026-12-14.json",
                             ROOT / "docs/evidence/alfworld-v4-stage1-audit-2026-12-14.json"]))
    for seed in SEEDS:
        path = HISTORICAL / "prepared" / f"{seed}.json"
        payload = readonly(path, prepared["seeds"][str(seed)])
        if prepared_science_sha(payload) != freeze["prepared_seeds_science_sha256"][str(seed)]:
            raise PermissionError("historical preparation science SHA changed")
        found[str(path.relative_to(ROOT))] = prepared["seeds"][str(seed)]
    return found


def validate_folds(trials):
    all_floors = defaultdict(set)
    games = defaultdict(set)
    family_training = set()
    for trial in trials:
        q_floors = {case.floor for case in trial.qualification}
        train_key = trial.key.family, trial.train.game
        if (len(trial.qualification) != 3 or len(q_floors) != 3 or len(trial.query) != 2
                or len({case.game for case, _ in trial.query}) != 2 or train_key in family_training):
            raise PermissionError("S1 requires one new training scene, three floors, and two query scenes per SPI")
        family_training.add(train_key)
        for role, cases in (("train", [trial.train]), ("qualification", trial.qualification),
                            ("query", [case for case, _ in trial.query])):
            all_floors[role].update(case.floor for case in cases)
            games[role].update(case.game for case in cases)
    for roles in (all_floors, games):
        if len(set.union(*roles.values())) != sum(map(len, roles.values())):
            raise PermissionError("S1 training, qualification and query must have disjoint floors and paths")
    return {role: sorted(floors) for role, floors in all_floors.items()}


def seed_stream(seed, prepared, catalogue):
    """Select paired source learning examples using the public frozen seed pool."""
    if [tuple(row["spi"]) for row in catalogue] != STREAM:
        raise PermissionError("the twelve SPI arrival order changed")
    pool = training_pool(prepared)
    used, stream = set(), []
    for position, row in enumerate(catalogue):
        spi = tuple(row["spi"])
        _, key, _ = decode_example(row["training"])
        ordered = sorted(pool[spi], key=lambda x: (sha256(f"{seed}:skill-efficiency:{x[0].game}".encode()).digest(), x[0].game))
        eligible = [(case, lesson) for case, cand, lesson in ordered if cand == key and (key.family, case.game) not in used]
        if not eligible:
            raise PermissionError(f"seed {seed} lacks a distinct public training scene for {spi}")
        training, lesson = eligible[0]
        used.add((key.family, training.game))
        qualification = tuple(Example(op_tuple["game"], op_tuple["floor"], tuple(op_tuple["prefix"]), spi[0],
                                      op_tuple["r"], op_tuple["obj"]) for op_tuple in row["qualification"])
        query = tuple((example, decision) for example, q_key, decision in map(decode_example, row["query"]) if q_key == key)
        stream.append(Trial(position, spi, key, training, lesson, qualification, query))
    validate_folds(stream)
    return stream


def snapshot_candidates(seed, policy_type, family, evolve, lessons):
    """Freeze a full skill-family learning trajectory using training inputs only."""
    torch.random.default_generator.manual_seed(seed)
    skills = BoundSkills(torch.device("cpu"), evolve=evolve, policy_type=policy_type)
    result = {}
    for position, lesson in lessons:
        model = skills.instantiate(family)
        snapshots = {}
        for k in range(GRID[-1] + 1):
            if k in GRID:
                snapshots[k] = model.frozen()
            if k != GRID[-1]:
                skills.adapt(model, [lesson])
        result[position] = skills.versions[family], snapshots
        skills.commit_sources(position, {family: [lesson]})
    return result, skills.optimizer_steps


def evaluate_candidates(protocol, policy_type, stream, candidates, ledger):
    result = []
    for trial in stream:
        version, snapshots = candidates[trial.position]
        for k, weights in snapshots.items():
            actor = policy_type.from_frozen(weights, torch.device("cpu")).eval().requires_grad_(False)
            module, receipts = qualify_cases(protocol, trial.key, actor, trial.qualification, ledger)
            if len(receipts) != 3 or {floor for floor, _, _ in receipts} != {case.floor for case in trial.qualification}:
                raise RuntimeError("native qualification did not cover its three frozen floors")
            hits = sum(actor.select(row.observation, row.goal, row.actions) == row.goal.command for _, row in trial.query)
            result.append(dict(position=trial.position, k=k, source_version=version, qualified=module is not None,
                               qualifications=[value for _, _, value in receipts], query_hits=hits,
                               query_n=len(trial.query), weights_sha256=sha256(weights).hexdigest()))
    return result


def run_curve(args):
    seed, feature, family, evolve, protocol, stream, scratch = args
    cpu_only(1)
    sandbox(scratch)
    policy_type = POLICIES[feature]
    lessons = [(trial.position, trial.lesson) for trial in stream]
    candidates, updates = snapshot_candidates(seed, policy_type, family, evolve, lessons)
    ledger = InteractionLedger(20000)
    scores = evaluate_candidates(protocol, policy_type, stream, candidates, ledger)
    return dict(seed=seed, feature=feature, family=family, arm="evolved" if evolve else "cold", scores=scores,
                updates=updates, qualification_ledger=check_ledger(ledger))


def plan_payload(protocol, streams):
    split = split_for(protocol)
    seen = {}
    for stream in streams.values():
        validate_folds(stream)
        for trial in stream:
            for role, cases in (("development", (trial.train, *(case for case, _ in trial.query))),
                                ("qualification", trial.qualification)):
                for case in cases:
                    if split.validate(case.game, role) != case.floor:
                        raise PermissionError("bound game differs from its S1 floor")
                    if case.game not in seen:
                        root = Path(protocol["corpus"]["root"])
                        path = local_path(root / case.game, (root / "train",))
                        seen[case.game] = sha(path)
                        game_path(protocol, case.game, role, seen[case.game])
    return dict(seeds=list(SEEDS), budgets=list(GRID), workers=CPU_WORKERS,
                features=list(POLICIES), catalogue_sha256=sha(SOURCE), scene_sha256=seen,
                stream={str(seed): [dict(position=trial.position, spi=trial.spi,
                                         training=encode_example(trial.train, trial.key, trial.lesson),
                                         qualification=[dict(game=case.game, floor=case.floor, prefix=case.prefix,
                                                             r=case.r, obj=case.obj) for case in trial.qualification],
                                         query=[encode_example(case, trial.key, record) for case, record in trial.query])
                                    for trial in stream] for seed, stream in streams.items()})


def execute(output):
    cpu_only(1)
    started = monotonic()
    output.mkdir(parents=True, exist_ok=False)
    before = historical_pins()
    publish(output / "historical-pins-before.json", before)
    freeze = readonly(FREEZE, PINS[FREEZE])
    if tuple(freeze["seeds"]) != SEEDS:
        raise PermissionError("S1 supplement must use the shared five seeds")
    pins = json.loads(CONFIG.read_bytes())
    parent = readonly(ROOT / pins["parent_freeze"], pins["parent_freeze_sha256"])["protocol"]
    folds = pins["development_gate"]["floor_folds"]
    roles = {**parent["corpus"]["floorplans"], "development": sorted(set(folds["training"]) | {5, 224, 306}),
             "qualification": folds["qualification"]}
    protocol = {**parent, "corpus": {**parent["corpus"], "floorplans": roles}}
    catalogue = readonly(SOURCE, sha(SOURCE))["stream"]
    streams = {}
    for seed in SEEDS:
        path = PREPARED / f"{seed}.json"
        prepared = readonly(path, sha(path))
        if prepared_science_sha(prepared) != freeze["prepared_seeds_science_sha256"][str(seed)]:
            raise PermissionError("seed training pool differs from the frozen preparation")
        streams[seed] = seed_stream(seed, prepared, catalogue)
    plan = publish(output / "plan.json", plan_payload(protocol, streams))
    context = multiprocessing.get_context("spawn")
    jobs = [(seed, feature, family, evolved, protocol, [t for t in streams[seed] if t.key.family == family],
             output / "scratch" / str(seed) / feature / family / str(evolved))
            for seed in SEEDS for feature in POLICIES
            for family in ("NavigateTo", "ManipulateContainer", "TransferObject") for evolved in (False, True)]
    print(f"running {len(jobs)} skill-family trajectories with {CPU_WORKERS} CPU workers", flush=True)
    completed = {}
    with context.Pool(CPU_WORKERS, maxtasksperchild=1) as pool:
        for row in pool.imap_unordered(run_curve, jobs, chunksize=1):
            key = (row["seed"], row["feature"], row["family"], row["arm"])
            completed[key] = row
            if len(completed) % 10 == 0:
                print(f"{len(completed)}/{len(jobs)} trajectories completed", flush=True)
    expected = {(seed, feature, family, "evolved" if evolve else "cold") for seed, feature, family, evolve, *_ in jobs}
    if set(completed) != expected:
        raise RuntimeError("not all S1 trajectories completed")
    raw_pin = publish(output / "runs.json", dict(plan_sha256=plan, runs=[completed[key] for key in sorted(completed)]))
    after = historical_pins()
    if before != after:
        raise PermissionError("v4 historical seals changed during the supplement")
    publish(output / "historical-pins-after.json", after)
    publish(output / "timing.json", dict(elapsed_seconds=monotonic() - started, sealed_files=len(after), runs_sha256=raw_pin))
    print(f"runs SHA-256 {raw_pin}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    execute(local_path(args.output, ("logs/alfworld-kecrl-v1",)))
