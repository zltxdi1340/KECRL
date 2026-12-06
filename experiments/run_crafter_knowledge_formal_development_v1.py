"""有界测量时序取证和多步任务，只有 development 原生入口。"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

from experiments.crafter_knowledge_composition_v1 import (
    DIAGNOSTIC_ARMS, CompositionPlannerV1, Navigation, RgbLocalMaterials, development_views,
)
from experiments.crafter_knowledge_formal_producer_v1 import (
    MAX_CLONES, MAX_STEPS, FormalProducerV1, NativeCrafterRoom, PartitionLedger, build_manifest,
    initial_candidate, initial_error, inventory, native_source_hashes, register, relation, requests, scope, statistics,
)
from experiments.crafter_knowledge_formal_scenes_v1 import ROOTS, development_schedule
from experiments.crafter_knowledge_variance_v7 import ROOT, file_sha256, public_facts, verify_sources, write_json
from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
from src.knowledge.evidence_v2 import canonical, fingerprint
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


CONFIG = ROOT / "configs/crafter_knowledge_formal_development_v1.json"
VERSION = "crafter_knowledge_formal_development_v1"


def statements():
    return dict(K0_stone=initial_candidate(), sword=relation("diagnostic_sword", "wood_sword"),
                pickaxe=relation("diagnostic_pickaxe_wood1", "wood_pickaxe"), wrong_threshold=initial_error())


def query_plan(blocks, declared):
    entries = []
    for block in blocks:
        for probe in block["probes"]:
            scene, name = probe["scene"], probe["mechanism"]
            queries = requests(scene, declared[name])
            if name == "wrong_threshold":
                queries = [q for q in queries if q["predicate"] == inventory("wood", 2)]
            for query in queries:
                entries.append(dict(root_seed=block["root_seed"], stage=probe["stage"], mechanism=name, query=query))
    return entries


def preflight():
    config = json.loads(CONFIG.read_text())
    if (config["protocol_id"] != VERSION or config["role"] != "development" or config["root_seeds"] != list(ROOTS)
            or config["device"] != "cpu" or config["threads"] != 1 or config["parameter_updates"] != 0
            or any(config[k] is not False for k in ("formal_scientific_freeze", "initialization_payload_access",
                                                   "confirmation_payload_access", "final_downstream_payload_access", "retry_allowed"))):
        raise PermissionError("执行配置必须保持 development、单线程和封存权限")
    expected_env = {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if any(os.environ.get(key) != val for key, val in expected_env.items()):
        raise RuntimeError("需通过项目存储脚本设置 GPU 不可见与 CPU 单线程")
    blocks = development_schedule()
    entries = query_plan(blocks, statements())
    probe_scenes = [p["scene"] for block in blocks for p in block["probes"]]
    task_scenes = [scene for block in blocks for scene in block["tasks"]]
    all_scenes = probe_scenes + task_scenes
    if any(len({scene[k] for scene in all_scenes}) != len(all_scenes) for k in ("scene_id", "seed", "base_world_id")):
        raise ValueError("开发用途间的场景身份碰撞")
    if len({fingerprint(s["room"]) for s in task_scenes}) < 5:
        raise ValueError("多步开发场景的实质布局不足")
    p, t = len(entries), len(task_scenes) * len(DIAGNOSTIC_ARMS)
    if config["probe_limits"] != dict(construct=p, reset=p, controlled_rebuild=p, env_step=p*MAX_STEPS, clone=p*MAX_CLONES, probe=p):
        raise ValueError("探针预算需覆盖事前场景和完整最坏 H1 保证")
    if config["task_limits"] != dict(construct=t, reset=t, controlled_rebuild=t,
                                     env_step=len(DIAGNOSTIC_ARMS)*sum(s["max_steps"] for s in task_scenes), clone=0, probe=0):
        raise ValueError("多步预算需与冻结清单完全一致")
    sources = native_source_hashes()
    files = [Path(__file__), Path(__file__).with_name("crafter_knowledge_composition_v1.py"),
             Path(__file__).with_name("audit_crafter_knowledge_formal_development_v1.py"), CONFIG,
             ROOT / "tests/test_crafter_knowledge_formal_v1.py",
             ROOT / "experiments/crafter_knowledge_deterministic_planner_v2.py"]
    extras = {str(path.resolve()): file_sha256(path) for path in files}
    manifest = build_manifest("formal-development-v1", "development", probe_scenes,
                              [entry["query"] for entry in entries], sources=sources)
    return dict(schema_version=VERSION, role="development", python=sys.executable,
                python_version=platform.python_version(), environment=expected_env, config=config,
                seed_blocks=blocks, probes=entries, manifest=manifest, source_sha256={**sources, **extras},
                layout_count=len({fingerprint(s["room"]) for s in task_scenes}), actual_native_env_steps=0)


def execute_task(scene, arm, knowledge, planner, grounder, ledger):
    ledger.reserve(env_step=scene["max_steps"], reset=1, controlled_rebuild=1, construct=1)
    first, start = len(ledger.rows), time.perf_counter()
    world = NativeCrafterRoom(scene, ledger, grounder)
    decisions = []
    try:
        packet = world.executor.execute(world, "noop")
        initial = public_facts(packet)
        rgb_sha256 = hashlib.sha256(packet["rgb"].tobytes()).hexdigest()
        state = Navigation(tuple(scene["facing"]))  # 公开任务朝向简报。
        for _ in range(scene["max_steps"] - 1):
            action, reason = planner.action(packet, state, knowledge)
            if action is None:
                break
            packet = world.executor.execute(world, action)
            state.advance(action)
            decisions.append(dict(action=action, reason=reason))
            if packet["inventory"].get("stone_pickaxe", 0) > 0 or packet.get("done"):
                break
        final = public_facts(packet)
    finally:
        world.close()
    rows = ledger.rows[first:]
    physical = [r["attempt_id"] for r in rows]
    counts = dict(Counter(r["kind"] for r in rows))
    success = final["inventory"].get("stone_pickaxe", 0) > 0 and final["inventory"].get("wood_pickaxe", 0) > 0
    return dict(scene_id=scene["scene_id"], root_seed=scene["root_seed"], variant=scene["variant"], arm=arm,
                step_cap=scene["max_steps"], initial_public=initial, initial_rgb_sha256=rgb_sha256,
                final_public=final, decisions=decisions, counts=counts, physical_ids=physical,
                success=success, seconds=time.perf_counter() - start)


def execute(reference, expected_sha256, output):
    checked = preflight()
    if fingerprint(reference) != expected_sha256 or canonical(checked) != canonical(reference):
        raise PermissionError("源码、预算或事前场景与已核对预检不符")
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "results"):
        raise PermissionError("开发校准必须使用项目 results 下的新目录")
    output.mkdir(exist_ok=False)
    write_json(output / "preflight.json", checked)
    config, source = checked["config"], checked["manifest"]
    ledgers = {}
    for kind in ("probe", "task"):
        folder = output / kind
        folder.mkdir()
        (folder / "frames").mkdir()
        (folder / "rows").mkdir()
        ledgers[kind] = PartitionLedger(config[kind + "_limits"], "development", output=folder / "execution-ledger.jsonl",
                                        frames=folder / "frames", wall_seconds=config["wall_seconds_cap"])
    start = time.perf_counter()
    grounder = CrafterPublicGrounder(assume_legal_player_cell=True)
    planner = CompositionPlannerV1(RgbLocalMaterials(grounder))
    views = development_views()
    producer = FormalProducerV1(source, expected_manifest_sha256=fingerprint(source), ledger=ledgers["probe"], grounder=grounder)
    engine = KnowledgeEvolutionV2(statistics(config["probe_limits"]["env_step"]), scope=scope("native"), authorities=[producer.authority])
    declared = statements()
    for candidate in declared.values():
        register(engine, candidate)
    probes, tasks = [], []
    try:
        for root in checked["seed_blocks"]:
            root_seed = root["root_seed"]
            verify_sources(checked["source_sha256"])
            for entry in checked["probes"]:
                if entry["root_seed"] != root_seed:
                    continue
                started = time.perf_counter()
                result = producer.collect(engine, entry["query"], declared[entry["mechanism"]])
                record = dict(**entry, result=result, seconds=time.perf_counter() - started)
                probes.append(record)
                write_json(output / "probe" / "rows" / f"{len(probes):04d}.json", record)
                if result.get("reason") == "physical_execution_failed" or result["status"] == "not_executed":
                    raise RuntimeError("物理探针执行停止，保留实际成本与回执")
            for index, scene in enumerate(root["tasks"]):
                shift = (index + ROOTS.index(root_seed)) % len(DIAGNOSTIC_ARMS)
                for arm in DIAGNOSTIC_ARMS[shift:] + DIAGNOSTIC_ARMS[:shift]:
                    row = execute_task(scene, arm, views[arm], planner, grounder, ledgers["task"])
                    tasks.append(row)
                    write_json(output / "task" / "rows" / f"{len(tasks):04d}.json", row)
            print(json.dumps(dict(root_seed=root_seed, completed_probe_pairs=len(probes), completed_tasks=len(tasks))), flush=True)
        verify_sources(checked["source_sha256"])
        if time.perf_counter() - start > config["wall_seconds_cap"]:
            raise RuntimeError("开发校准结束时超出声明壁钟")
    except BaseException as exc:
        write_json(output / "failure.json", dict(error_type=type(exc).__name__, probe_count=len(probes), task_count=len(tasks),
            counts={k: l.counts for k, l in ledgers.items()}, retry_allowed=False))
        raise
    finally:
        archive_sha = write_json(output / "probe-receipts.json", producer.archive())
        checkpoint_sha = write_json(output / "engine.json", engine.to_dict())
    summary = dict(status="completed_development", role="development", probe_count=len(probes), task_count=len(tasks),
                   ledgers={k: l.summary() for k, l in ledgers.items()}, wall_seconds=time.perf_counter()-start,
                   parameter_updates=0, initialization_accesses=0, confirmation_accesses=0, final_downstream_accesses=0,
                   archive_sha256=archive_sha, checkpoint_sha256=checkpoint_sha)
    result_sha = write_json(output / "result.json", summary)
    files = {str(p.relative_to(output)): file_sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
    index_sha = write_json(output / "artifact-index.json", dict(role="development", files=files))
    return dict(result_sha256=result_sha, artifact_index_sha256=index_sha, output=str(output), wall_seconds=summary["wall_seconds"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", type=Path, required=True, help="事前预检，也用作执行的冻结输入")
    parser.add_argument("--execute", type=Path, metavar="OUTPUT")
    parser.add_argument("--expected-preflight-sha256")
    args = parser.parse_args()
    if args.execute is None:
        checked = preflight()
        sha = write_json(args.preflight, checked)
        result = dict(preflight_sha256=sha, probes=len(checked["probes"]), layouts=checked["layout_count"], native_env_steps=0)
    else:
        if args.expected_preflight_sha256 is None:
            parser.error("执行须提供独立预检 SHA")
        result = execute(json.loads(args.preflight.read_text()), args.expected_preflight_sha256, args.execute)
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
