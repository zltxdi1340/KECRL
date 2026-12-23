"""ICML B knowledge only. The only native CLI reads a separately pinned phase freeze."""
from dataclasses import asdict
from functools import partial
import json
from pathlib import Path
import sys
import time

from experiments import audit_and_score_crafter_formal_v2 as audit
from experiments.icml_custody_v3 import ALLOC, BASE, B_ROOTS, CHECK, ROLES, k, km, p, r
from experiments.alfworld_kecrl_v36_custody import landlock
from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder

INDEX = "98c65ef6a4ce299d30043a263c52749353765807e3883fa8b94f47ed3a8ac6c8"
LOCAL = k.ROOT/"results/icml-b3-knowledge-20261219"
FREEZE = k.ROOT/"configs/icml_b3_knowledge_freeze_20261219.json"
ARMS = dict(initialization=r.COMMON, acquisition=r.VERIFIED, confirmation=r.VERIFIED)
STEP = dict(initialization=780, acquisition=26, confirmation=780)
WALL = 600


def caps(role):
    n = 13 if role == "acquisition" else 39
    pairs = 0 if role == "acquisition" else n
    return dict(construct=n, reset=n, controlled_rebuild=n, env_step=STEP[role], probe=pairs, clone=20*pairs)


def declaration():
    PIN = k.ROOT/"docs/icml-b3-knowledge-protocol-2026-12-19.md"
    files = [Path(__file__), PIN, k.ROOT/"tests/test_icml_knowledge_v3.py",
             k.ROOT/"experiments/icml_knowledge_batch_v3.py"]
    # Pin local modules actually loaded, including storage and audit dependencies.
    for module in tuple(sys.modules.values()):
        source = getattr(module, "__file__", None)
        if source and str(source).endswith(".py") and any(
                Path(source).resolve().is_relative_to(k.ROOT/sub) for sub in ("src", "experiments")):
            files.append(Path(source).resolve())
    sources = dict(k.native_source_hashes(), **{str(f): k.file_sha256(f) for f in files})
    return dict(phase="icml-b3-independent-knowledge", release="knowledge_only",
                terminal_execution=False, training=False, scoring=False, roles=list(ROLES),
                roots=list(B_ROOTS), index_sha256=INDEX, source_sha256=sources,
                statistics=k.statistics(1560), limits={role: caps(role) for role in ROLES},
                root_wall_seconds=WALL, executable=sys.executable, python=sys.version,
                cpu_threads=1, local=str(LOCAL), archive=str(BASE/"knowledge"), stop_on_fault=True)


def admit(root, expected):
    r.check_runtime()
    CHECK(root in B_ROOTS and type(root) is int and LOCAL.resolve() == LOCAL, "root or storage")
    CHECK(p.read(FREEZE, expected) == declaration(), "knowledge binding")
    index = p.read(ALLOC/"index.json", INDEX)
    row = index["roots"][str(root)]
    manifests = {}
    for role in ROLES:
        path = ALLOC/role/f"{root}.json"
        CHECK(path.resolve() == path, "manifest location")
        manifest = p.read(path, row[role])
        CHECK(manifest["root_seed"] == root and manifest["backend"] == "native" and
              manifest["partition"] == role and all(s["partition"] == role for s in manifest["scenes"]),
              "crossed roles")
        if role != "acquisition":
            CHECK(k.fingerprint(r.producer_manifest(manifest)) == row[role+"_producer"], "source drift")
        manifests[role] = manifest
    return manifests


def collect(producer, engine, mechanism, queries):
    for query in queries:
        result = producer.collect(engine, query, mechanism)
        CHECK(result.get("physical_verdict") and result["actual_steps"] > 0, "unfinished query")


def candidate(tasks, backend):
    proposed = [r.task_candidate(t, "wood_pickaxe", backend) for t in tasks]
    return proposed[0] if proposed and all(x == proposed[0] for x in proposed) else None


def view(engine, declared):
    confirmed = k.current_confirmed(engine, declared)
    return {m.target["item"]: asdict(m) for m in confirmed}


def measure(folder, manifests, backend, factory=None, *, expected=None):
    if backend == "native":
        root = manifests["initialization"]["root_seed"]
        CHECK(folder == LOCAL/str(root) and manifests == admit(root, expected), "native allocation")
        folder.mkdir(mode=0o700)
        restrict(folder, True)
    else:
        CHECK(backend == "synthetic" and all(m["backend"] == backend for m in manifests.values()), "synthetic only")
    start = time.perf_counter()
    CHECK((backend == "synthetic") == (factory is not None), "factory scope")
    ground = CrafterPublicGrounder(assume_legal_player_cell=True) if backend == "native" else None
    ledgers, producers = {}, {}
    for role in ROLES:
        ledger = r._make_ledger(folder, role, ARMS[role], backend, started=start, wall_seconds=WALL)
        ledger.limits = caps(role)
        ledgers[r.book_path(role, ARMS[role])] = ledger
        if role != "acquisition":
            producers[role] = r.producer_for(manifests[role], ledger=ledger, grounder=ground, synthetic_factory=factory)
    init, confirm = producers.values()
    engine = k.KnowledgeEvolutionV2(k.statistics(1560), scope=k.scope(backend),
                                    authorities=[init.authority, confirm.authority])
    stone, wrong = k.initial_candidate(backend), k.initial_error(backend)
    k.register(engine, stone)
    collect(init, engine, stone, init.manifest["queries"])
    k.register(engine, wrong)
    planner = r.DeterministicCrafterPlanner(r.ACTION_NAMES, k.scope(backend))
    acquisition = ledgers[r.book_path("acquisition", r.VERIFIED)]
    tasks = [r._task(scene, acquisition, factory or partial(r._NativeTaskRoom, grounder=ground),
                     planner, [], backend) for scene in manifests["acquisition"]["scenes"]]
    revised = candidate(tasks, backend)
    queries = confirm.manifest["queries"]
    CHECK(len(queries) == 39 and all(q["predicate"] == k.inventory("wood", 2) for q in queries[:13]),
          "threshold order")
    collect(confirm, engine, wrong, queries[:13])
    declared = {stone.id: stone, wrong.id: wrong}
    if revised:
        declared[revised.id] = revised
        k.register(engine, revised, derived_from=wrong.id)
        collect(confirm, engine, revised, queries[13:])
        rejected = [engine.propositions[key].status for key, c in k.specs(wrong)
                    if c["kind"] == "necessity" and c["subject"] == k.predicate_subject(k.inventory("wood", 2))]
        if rejected == ["rejected"] and revised.id in engine.confirmed_mechanism_ids():
            k.supersede(engine, wrong, revised)
    for role, producer in producers.items():
        k.write_json(folder/f"{role}-probe-archive.json", producer.archive())
    r._book_outputs(folder, ledgers)
    k.write_json(folder/"tasks.json", tasks)
    k.write_json(folder/"snapshot.json", engine.to_dict())
    elapsed = time.perf_counter()-start
    CHECK(elapsed <= WALL, "wall cap")
    receipt = dict(root=manifests["acquisition"]["root_seed"], phase="knowledge", status="sealed",
                   backend=backend, counts=r._counts(ledgers), seconds=elapsed, projection=view(engine, declared))
    k.write_json(folder/"receipt.json", receipt)
    return receipt


def audit_root(folder, manifests, backend):
    receipt = km.load(folder/"receipt.json")
    CHECK(receipt["backend"] == backend and receipt["phase"] == "knowledge" and receipt["status"] == "sealed"
          and receipt["root"] == manifests["acquisition"]["root_seed"] and 0 < receipt["seconds"] <= WALL
          and set(receipt["counts"]) == {r.book_path(role, ARMS[role]) for role in ROLES}, "scope")
    ground = CrafterPublicGrounder(assume_legal_player_cell=True) if backend == "native" else None
    books, images, counts = audit._journals(folder, receipt)
    for name, rows in books.items():
        limits = caps(name.split("/")[0])
        CHECK(all(n <= limits[key] for key, n in receipt["counts"][name].items()), "overrun")
        if backend == "native":
            CHECK(set(images[name]) == {key for key, row in rows.items() if row["kind"] == "env_step"}
                  and all(images[name][i]["scene_id"] == rows[i]["scene_id"] for i in images[name]), "frame set")
    tasks = km.load(folder/"tasks.json")
    name = r.book_path("acquisition", r.VERIFIED)
    planner = r.DeterministicCrafterPlanner(r.ACTION_NAMES, k.scope(backend))
    CHECK([key for t in tasks for key in t["ledger_ids"]] == list(books[name]), "unassigned task cost")
    for scene, task in zip(manifests["acquisition"]["scenes"], tasks, strict=True):
        CHECK(task["scene_id"] == scene["scene_id"] and task["arm"] == r.VERIFIED, "acquisition identity")
        audit._task_replay(task, scene, [], planner, [books[name][key] for key in task["ledger_ids"]],
                           images[name], folder/name/"frames", ground, backend)
    revised = candidate(tasks, backend)
    stone, wrong = k.initial_candidate(backend), k.initial_error(backend)
    declared = {m.id: m for m in (stone, wrong, revised) if m}
    sources = []
    for role in ("initialization", "confirmation"):
        source, archive = audit._replay_source(folder, manifests[role], list(declared.values()),
                                              books, images, backend, ground)
        expected = source.manifest["queries"]
        if role == "confirmation" and not revised:
            expected = expected[:13]
        ordered = sorted(archive["entries"].values(), key=lambda e: e["rows"][0]["attempt_id"])
        CHECK([entry["query"] for entry in ordered] == expected and all(
            not e["failure"] and e["trace"] is not None for e in ordered), "incomplete evidence")
        sources.append(source)
    engine = k.KnowledgeEvolutionV2.from_dict(km.load(folder/"snapshot.json"),
                                             authorities=[s.authority for s in sources])
    spent = books[name]
    acquisition_steps = sum(row["kind"] == "env_step" for row in spent.values())
    CHECK(engine.config == k.statistics(1560) and 1560-engine.budget_remaining+acquisition_steps == counts["env_step"]
          and engine.to_dict()["scope"] == k.scope(backend) and view(engine, declared) == receipt["projection"], "snapshot or charge")
    ready = False
    if revised and set(engine.confirmed_mechanism_ids()) == {stone.id, revised.id}:
        checks = [engine.propositions[key] for m in (stone, revised) for key, _ in k.specs(m)]
        rejected = [engine.propositions[key] for key, claim in k.specs(wrong)
                    if claim["kind"] == "necessity" and claim["subject"] == k.predicate_subject(k.inventory("wood", 2))]
        ready = (len(rejected) == 1 and rejected[0].status == "rejected" and rejected[0].counterevidence == 13
                 and all(prop.status == "confirmed" and prop.support == 13 for prop in checks)
                 and engine.lineage[revised.id]["derived_from"] == wrong.id
                 and [(e["kind"], e["parent_id"], e["child_id"]) for e in engine.extension_history]
                 == [("supersede", wrong.id, revised.id)])
    CHECK(counts["env_step"] <= sum(STEP.values()), "root budget")
    return dict(root=receipt["root"], ready=ready, steps=counts["env_step"], acquisition=acquisition_steps,
                pairs=counts["probe"], seconds=receipt["seconds"], projection=k.fingerprint(receipt["projection"]),
                snapshot=k.file_sha256(folder/"snapshot.json"), backend=backend, role_counts=receipt["counts"])


def restrict(folder, writing):
    landlock([k.ROOT/"experiments", k.ROOT/"src", Path(sys.prefix), Path("/usr"), Path("/etc"),
              Path("/proc"), Path("/dev/urandom"), folder], [Path("/dev/null")] + ([folder] if writing else []))


def index_files(folder):
    return {str(f.relative_to(folder)): k.file_sha256(f) for f in sorted(folder.rglob("*"))
            if f.is_file() and f != folder/"index.json"}


def main():
    mode, number, expected, *rest = sys.argv[1:]
    root = int(number)
    manifests = admit(root, expected)
    if mode == "collect" and not rest:
        folder = LOCAL/str(root)
        measure(folder, manifests, "native", expected=expected)
        k.write_json(folder/"index.json", index_files(folder))
        return dict(root=root, sha256=k.file_sha256(folder/"index.json"))
    CHECK(mode == "audit" and len(rest) == 1, "mode")
    folder = BASE/"knowledge"/str(root)
    CHECK(folder.resolve() == folder, "audit path")
    restrict(folder, False)
    CHECK(p.read(folder/"index.json", rest[0]) == index_files(folder), "archive integrity")
    return audit_root(folder, manifests, "native")


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
