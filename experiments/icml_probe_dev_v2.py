"""Paired Crafter probe design and bounded development-only physical calibration."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import sys
from time import monotonic

from experiments import crafter_knowledge_formal_producer_v1 as k
from experiments import audit_crafter_knowledge_formal_development_v1 as audit
from experiments.crafter_knowledge_formal_manifests_v2 import geometry_fingerprint
from experiments.crafter_knowledge_formal_scenes_v1 import probe_scene, validate_scene
from experiments.icml_claims_v1 import B_ROOTS, require
from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder

DEV = 2026121911
FOLDER = k.ROOT / "results/icml-probes-dev-20261219-v2"
REPS = 13
LANES = ("wrong_threshold", "pickaxe", "stone")
PAIRS = REPS * 6
PROBE_CAP = PAIRS * k.MAX_STEPS


def candidates():
    return dict(wrong_threshold=k.initial_error(),
                pickaxe=k.relation("public_wood_pickaxe_wood1_stone0", "wood_pickaxe"),
                stone=k.initial_candidate())


def schedule(roots, reps):
    """Dry-run identities only. No role conversion to acquisition or confirmation."""
    occupied, seeds = set(), set()
    declared = candidates()
    for root in roots:
        scenes, queries = [], []
        for lane, name in enumerate(LANES):
            mechanism = declared[name]
            for index in range(reps):
                slot = f"icml-b2-{name}-{index}"
                scene = probe_scene(root, slot, target=mechanism.target["item"],
                                    wood=2 if lane == 0 else 1, rotation=index % 4)
                # Old v2 atomic rooms have 6–14 outer obstacles. Keep the inner room intact.
                ring = [(i, j) for i in range(1, 8) for j in range(1, 8)
                        if max(abs(i-4), abs(j-4)) == 3]
                rng = random.Random(scene["seed"])
                for _ in range(128):
                    obstacles = set(rng.sample(ring, 15 + lane))
                    for x, y in ring:
                        scene["room"][x][y] = "stone" if (x, y) in obstacles else "grass"
                    geometry = geometry_fingerprint(scene["room"])
                    if geometry not in occupied:
                        break
                else:
                    raise ValueError("layout exhaustion")
                validate_scene(scene)
                require(scene["seed"] not in seeds, "duplicate native seed")
                seeds.add(scene["seed"])
                occupied.add(geometry)
                scenes.append(scene)
                for q in k.requests(scene, mechanism):
                    if lane or q["predicate"] == k.inventory("wood", 2):
                        queries.append(dict(mechanism=name, query=q))
        yield root, scenes, queries


def commitments():
    plans = {}
    for root, scenes, queries in schedule((DEV, *B_ROOTS), REPS):
        require(len(queries) == PAIRS, "probe schedule")
        if root != DEV:
            plans[root] = k.fingerprint(dict(root=root, scenes=scenes, queries=queries))
    return dict(role="design_only", executable=False, steps_cap=PROBE_CAP, roots=plans)


def inputs():
    _, scenes, queries = next(schedule([DEV], 1))
    manifest = k.build_manifest("icml-b2-dev", "development", scenes, [x["query"] for x in queries])
    counts = dict.fromkeys(("probe", "construct", "reset", "controlled_rebuild"), len(queries))
    return manifest, queries, dict(counts, env_step=len(queries)*k.MAX_STEPS, clone=len(queries)*k.MAX_CLONES)


def execute():
    from experiments.alfworld_kecrl_v36_custody import landlock
    manifest, queries, caps = inputs()
    require(FOLDER.resolve() == FOLDER, "physical development folder")
    FOLDER.mkdir(exist_ok=False)
    landlock([k.ROOT/"src", k.ROOT/"experiments", Path(sys.prefix), Path("/usr"), Path("/etc"),
              Path("/proc"), Path("/dev/urandom")], [FOLDER, Path("/dev/null")])
    (FOLDER/"frames").mkdir()
    k.write_json(FOLDER/"manifest.json", manifest)
    book = k.PartitionLedger(caps, "development", output=FOLDER/"execution-ledger.jsonl",
                             frames=FOLDER/"frames", wall_seconds=180)
    producer = k.FormalProducerV1(manifest, expected_manifest_sha256=k.fingerprint(manifest), ledger=book,
                                  grounder=CrafterPublicGrounder(assume_legal_player_cell=True))
    engine = k.KnowledgeEvolutionV2(k.statistics(caps["env_step"]), scope=k.scope("native"),
                                    authorities=[producer.authority])
    declared = candidates()
    for name, mechanism in declared.items():
        k.register(engine, mechanism, derived_from=declared["wrong_threshold"].id if name == "pickaxe" else None)
    items = []
    for expected in queries:
        result = producer.collect(engine, expected["query"], declared[expected["mechanism"]])
        require(result["status"] == "pending" and "physical_verdict" in result, "incomplete development probe")
        items.append(dict(**expected, result=result))
    k.write_json(FOLDER/"receipts.json", dict(items=items, archive=producer.archive(),
                                             engine=engine.to_dict(), counts=book.counts))
    return {p.name: k.file_sha256(p) for p in FOLDER.iterdir() if p.is_file()}


def readback():
    manifest, queries, caps = inputs()
    require(audit.load(FOLDER/"manifest.json") == manifest, "development source drift")
    saved = audit.load(FOLDER/"receipts.json")
    archive, declared = saved["archive"], candidates()
    physical, observations, counts = audit._read_physical(FOLDER, caps, saved["counts"])
    ground = CrafterPublicGrounder(assume_legal_player_cell=True)
    source = k.FormalProducerV1(manifest, expected_manifest_sha256=k.fingerprint(manifest))
    seen, outcomes = set(), []
    for expected, item in zip(queries, saved["items"], strict=True):
        entry = archive["entries"][item["result"]["attempt_id"]]
        require(entry["query"] == expected["query"] == item["query"] and not entry["failure"]
                and expected["mechanism"] == item["mechanism"], "wrong probe")
        for row in entry["rows"]:
            key = row["attempt_id"]
            require(key not in seen and physical[key] == row, "physical event mismatch")
            seen.add(key)
        audit._verify_room(entry["rows"], source.scenes[item["query"]["scene_id"]])
        audit._check_probe(FOLDER, entry, expected, item, observations, ground, declared)
        outcomes.append(item["result"]["physical_verdict"]["outcome"])
        if item["mechanism"] == "wrong_threshold":
            early = entry["trace"]["early"]
            derived = k.candidate_from_transition(early["launch"], early["rows"][0]["finish"], "wood_pickaxe")
            require(derived == declared["pickaxe"], "wood correction lacks public witness")
    require(set(physical) == seen and len(archive["entries"]) == len(queries), "unassigned operation")
    source.restore_archive(archive, list(declared.values()), expected_archive_sha256=k.fingerprint(archive))
    engine = k.KnowledgeEvolutionV2.from_dict(saved["engine"], authorities=[source.authority])
    require(not engine.confirmed_mechanism_ids() and not any(p.support or p.counterevidence
            for p in engine.propositions.values()) and caps["env_step"] - engine.budget_remaining == counts["env_step"],
            "development incorrectly promoted or charged")
    return dict(root=DEV, role="development_only", counts=counts, outcomes=outcomes, confirmed=0,
                diagnostic_view={m.target["item"]: asdict(m) for m in (declared["pickaxe"], declared["stone"])},
                receipts_sha256=k.file_sha256(FOLDER/"receipts.json"))


if __name__ == "__main__":
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.environ.get("OMP_NUM_THREADS") == "1", "CPU")
    start = monotonic()
    result = {"plan": commitments, "dev": execute, "audit": readback}[sys.argv[1]]()
    print(json.dumps(dict(seconds=monotonic()-start, data=result), sort_keys=True))
