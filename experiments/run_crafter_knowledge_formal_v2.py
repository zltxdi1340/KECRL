"""四臂根流执行器。知识阶段、全局封存与终局分别准入。"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import time

from experiments.crafter_knowledge_composition_v1 import CompositionPlannerV1, Navigation, RgbLocalMaterials
from experiments.crafter_knowledge_controlled_probe_v2 import ACTION_NAMES, ExecutionLedger, PublicPrimitiveExecutor
from experiments.crafter_knowledge_deterministic_planner_v2 import DeterministicCrafterPlanner
from experiments.crafter_knowledge_formal_manifests_v2 import (
    GROUPS, ROLES, ROOT, ROOT_SEEDS, RoleVault, central, load,
)
from experiments.crafter_knowledge_formal_producer_v1 import (
    INIT_ID, KINDS, FormalProducerV1, NativeCrafterRoom, build_manifest, candidate_from_transition,
    current_confirmed, initial_candidate, initial_error, inventory, native_source_hashes,
    register, requests, scope, specs, statistics, supersede,
)
from experiments.crafter_knowledge_variance_v7 import file_sha256, native_world_reset_counter, public_facts, write_json
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import canonical, fingerprint
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2


VERSION = "crafter_formal_execution_v2"
COMMON, EMPIRICAL, VERIFIED = "common_K0", "empirical_unverified", "verified_evolution"
STEP_CAPS = {"initialization": 780, "acquisition": 234, "confirmation": 2080, "final_downstream": 195}
EPISODE_CAPS = {"initialization": 39, "acquisition": 39, "confirmation": 104, "final_downstream": 15}


def check_runtime():
    for key, value in {"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                       "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}.items():
        if os.environ.get(key) != value:
            raise RuntimeError("每个 worker 必须运行在 CPU 单线程环境")


class RoleLedger(ExecutionLedger):
    def __init__(self, role, arm, *, started, wall_seconds=1200, output=None, frames=None):
        self.partition, self.arm = role, arm
        self.started, self.wall_seconds = started, wall_seconds
        episodes = EPISODE_CAPS[role]
        probe_pairs = episodes if role in {"initialization", "confirmation"} else 0
        super().__init__(dict(construct=episodes, reset=episodes, controlled_rebuild=episodes,
                              env_step=STEP_CAPS[role], clone=20*probe_pairs, probe=probe_pairs), output, frames)

    def reserve(self, **amounts):
        if time.perf_counter() - self.started >= self.wall_seconds:
            raise RuntimeError("根流活动壁钟耗尽")
        for key, value in amounts.items():
            if key not in self.limits or self.counts.get(key, 0) + value > self.limits[key]:
                raise RuntimeError(f"角色 {self.partition} 的 {key} 清单预算不足")

    def begin(self, kind, scene_id, **metadata):
        self.reserve(**{kind: 1})
        return super().begin(kind, scene_id, role=self.partition, arm=self.arm, **metadata)


def book_path(role, arm):
    return f"{role}/{arm}"


def _make_ledger(folder, role, arm, backend, *, started, wall_seconds):
    target = folder / book_path(role, arm)
    target.mkdir(parents=True, exist_ok=False)
    frames = None
    output = None
    if backend == "native":
        frames = target / "frames"
        frames.mkdir()
        output = target / "execution.jsonl"
    return RoleLedger(role, arm, started=started, wall_seconds=wall_seconds, output=output, frames=frames)


class _NativeTaskRoom(NativeCrafterRoom):
    """复用原生 step，只扩展公开任务的受控场景安装。"""
    def __init__(self, scene, ledger, grounder):
        if scene["partition"] != ledger.partition or ledger.partition not in {"acquisition", "final_downstream"}:
            raise PermissionError("普通任务工厂仅接收已准入的对应角色")
        import crafter
        from crafter import objects

        self.scene, self.ledger, self.grounder = deepcopy(scene), ledger, grounder
        self.executor = PublicPrimitiveExecutor()
        name = scene["scene_id"]
        row, start = ledger.begin("construct", name), time.perf_counter()
        with native_world_reset_counter() as resets:
            self._native = crafter.Env(area=(9, 9), seed=scene["seed"], reward=False, length=32)
        if tuple(self._native.action_names) != ACTION_NAMES:
            raise ValueError("版本化原生动作不匹配")
        ledger.finish(row, start, internal_world_resets=resets["calls"])
        row, start = ledger.begin("reset", name), time.perf_counter()
        with native_world_reset_counter() as resets:
            self._native.reset()
        ledger.finish(row, start, internal_world_resets=resets["calls"])
        row, start = ledger.begin("controlled_rebuild", name), time.perf_counter()
        world = self._native._world
        with native_world_reset_counter() as resets:
            world.reset(seed=scene["seed"])
        for x, column in enumerate(scene["room"]):
            for y, material in enumerate(column):
                world[x, y] = material
        player = objects.Player(world, tuple(scene["spawn"]))
        player.facing = tuple(scene["facing"])
        player.inventory.update(scene["initial_inventory"])
        world.add(player)
        self._native._player, self._native._last_health = player, player.health
        self._native._update_time()
        self._near, self._far, self._done = None, None, False
        self._public = self._live_packet()
        signature = self._audit_signature()
        ledger.finish(row, start, internal_world_resets=resets["calls"],
                      actual_room_sha256=fingerprint(signature["materials"]),
                      actual_initial_sha256=fingerprint(dict(room=signature["materials"],
                          facing=scene["facing"], spawn=scene["spawn"], initial_inventory=public_facts(self._public)["inventory"])))


def producer_manifest(manifest):
    """将已准入清单投影到历史原子生产者的严格字段。"""
    backend, role = manifest["backend"], manifest["partition"]
    if role not in {"initialization", "confirmation"}:
        raise PermissionError("普通任务/终局不能生产原子确认回执")
    keys = ("scene_id", "base_world_id", "partition", "seed", "target_item", "room", "facing",
            "initial_inventory", "table_near", "table_far")
    scenes = [{key: scene[key] for key in keys} | {"purpose": "atomic_probe"} for scene in manifest["scenes"]]
    queries = []
    for scene, original in zip(scenes, manifest["scenes"]):
        lane = original["lane"]
        if lane in {"measure_K0", "maintain_stone"}:
            queries.extend(requests(scene, initial_candidate(backend)))
        elif lane == "wrong_wood2":
            queries.append(dict(scene_id=scene["scene_id"], predicate=inventory("wood", 2)))
        else:
            queries.extend([dict(scene_id=scene["scene_id"], predicate=inventory("wood")),
                            dict(scene_id=scene["scene_id"], predicate={"name": "nearby", "object": "table"})])
    source = native_source_hashes() if backend == "native" else {}
    return build_manifest(f"formal-v2-{manifest['root_seed']}-{role}", role, scenes, queries, backend=backend, sources=source)


def producer_for(manifest, *, ledger=None, grounder=None, synthetic_factory=None):
    """仅由阶段 worker 或评分器在通过 RoleVault 后调用。"""
    raw = producer_manifest(manifest)
    sha = fingerprint(raw)
    permit = None
    if manifest["backend"] == "native":
        permit = dict(partition=manifest["partition"], manifest_sha256=sha, formal_scientific_freeze=True,
                      execution_allowed=True, final_downstream_payload_access=False)
    return FormalProducerV1(raw, expected_manifest_sha256=sha, ledger=ledger, grounder=grounder,
                            synthetic_factory=synthetic_factory, permit=permit,
                            expected_permit_sha256=fingerprint(permit) if permit is not None else None)


def _dto(mechanism):
    return json.loads(json.dumps(asdict(mechanism)))


def item(mechanism, origin):
    return dict(mechanism=_dto(mechanism), origin=origin)


def k0_projection(backend, engine):
    correct, injected = initial_candidate(backend), initial_error(backend)
    confirmed = current_confirmed(engine, {correct.id: correct})
    if [m.id for m in confirmed] != [INIT_ID]:
        raise RuntimeError("合法初始化未产生已确认的共同正确条目")
    return [item(confirmed[0], "measured_initialization"), item(injected, "experimental_injection")]


def planning_view(rows, backend, *, composition=False):
    """转给固定规划器的当前条目。科学认知标签仍留在原生核心。"""
    result = []
    for row in rows:
        m = Mechanism(**row["mechanism"])
        if m.applicability_scope != scope(backend):
            raise PermissionError("当前知识项的来源后端不同")
        # 合成组合沿用 v1 固定逻辑。原生和合成知识快照始终分别绑定。
        result.append(replace(m, cognitive_status="confirmed",
                              applicability_scope=scope("native") if composition else m.applicability_scope))
    return result


def _candidate_rank(row):
    pred = row["mechanism"]["p_start"]
    thresholds = {p["item"]: p["threshold"] for p in pred if p["name"] == "inventory_at_least"}
    return thresholds.get("wood", 0), thresholds.get("stone", 0), row["mechanism"]["id"]


def empirical_update(view, candidate):
    if candidate is None:
        return
    target = candidate.target
    existing = [row for row in view if row["mechanism"]["target"] == target]
    new = item(candidate, "public_success")
    if existing and _candidate_rank(min(existing, key=_candidate_rank))[:2] <= _candidate_rank(new)[:2]:
        return
    view[:] = [row for row in view if row["mechanism"]["target"] != target] + [new]


def project_verified(common, engine, declared):
    active = current_confirmed(engine, declared)
    removed = {r["parent_id"] for r in engine.extension_history if r["kind"] == "supersede"}
    result = [item(m, "measured_initialization" if m.id == INIT_ID else "verified_confirmation") for m in active]
    result.extend(deepcopy(row) for row in common if row["origin"] == "experimental_injection"
                  and row["mechanism"]["id"] not in removed)
    return result


def _packet_record(packet, backend):
    facts = public_facts(packet)
    rgb = packet["rgb"]
    if backend == "native":
        facts["rgb_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
    else:
        facts["local_tiles"] = [[x, y, value] for (x, y), value in sorted(rgb.items())]
        facts["rgb_sha256"] = fingerprint(facts["local_tiles"])
    return facts


def task_actions(phase, planner, packet, nav, scene, active):
    if phase == "final_downstream":
        return planner.action(packet, nav, active)
    target = inventory(scene["target_item"])
    no_mechanism = not any(m.target == target for m in active)
    attempt = no_mechanism and target["item"] not in nav.public_attempts
    decision = planner.plan(target, public_facts(packet), active, fallback_index=nav.fallback_index,
                            allow_public_goal_attempt=attempt)
    if attempt:
        nav.public_attempts.add(target["item"])
    nav.fallback_index = decision.next_fallback_index
    return decision.action_name, decision.reason


def reached(phase, scene, packet):
    acquired = packet["inventory"].get(scene["target_item"], 0) > 0
    return acquired and (phase != "final_downstream" or packet["inventory"].get("wood_pickaxe", 0) > 0)


def _task(scene, ledger, factory, planner, view, backend):
    phase = scene["partition"]
    ledger.reserve(env_step=scene["step_cap"], reset=1, construct=1, controlled_rebuild=1)
    begin = len(ledger.rows)
    room = factory(scene, ledger)
    try:
        first = room.executor.execute(room, "noop")
        packet = first
        observations = [_packet_record(packet, backend)]
        actions = [dict(action="noop", reason="public_initial_observation")]
        nav = Navigation(tuple(scene["facing"]))
        active = planning_view(view, backend, composition=phase == "final_downstream")
        for _ in range(scene["step_cap"] - 1):
            if reached(phase, scene, packet) or packet.get("done", False):
                break
            action, reason = task_actions(phase, planner, packet, nav, scene, active)
            if action is None:
                break
            packet = room.executor.execute(room, action)
            nav.advance(action)
            actions.append(dict(action=action, reason=reason))
            observations.append(_packet_record(packet, backend))
        success = reached(phase, scene, packet)
    finally:
        room.close()
    return dict(scene_id=scene["scene_id"], stage=phase, arm=ledger.arm, actions=actions, observations=observations,
                success=success, step_cap=scene["step_cap"], spent=len(actions), view_sha256=fingerprint(view),
                ledger_ids=[r["attempt_id"] for r in ledger.rows[begin:]])


def task_candidate(task, goal, backend):
    for before, after in zip(task["observations"], task["observations"][1:]):
        candidate = candidate_from_transition(public_facts(before), public_facts(after), goal, backend=backend)
        if candidate is not None:
            return candidate
    return None


def _proposal(candidates, candidate):
    if candidate is not None:
        subset = [item(m, "public_success") for m in candidates.values()]
        empirical_update(subset, candidate)
        candidates.clear()
        candidates.update({row["mechanism"]["target"]["item"]: Mechanism(**row["mechanism"]) for row in subset})


def _replay_init(earlier, producer, engine, mechanism):
    register(engine, mechanism)
    for op in earlier.operations:
        if op["event"] == "attempt":
            engine.record_attempt(producer.authority.certify_attempt(op["receipt"]))
        elif op["event"] == "record":
            engine.record(op["id"], op["observation"], producer.authority.certify(op["evidence"]))


def _initialize(producer, engine, backend, events):
    mechanism = initial_candidate(backend)
    if len(producer.manifest["scenes"]) != 13 or len(producer.manifest["queries"]) != 39:
        raise ValueError("共同 K0 取证须满足冻结场景和条件数")
    register(engine, mechanism)
    for query in producer.manifest["queries"]:
        result = producer.collect(engine, query, mechanism)
        events.append(dict(query=query, result=result))
        if result.get("reason") == "physical_execution_failed" or result["status"] == "not_executed":
            raise RuntimeError("共同 K0 取证发生技术故障，保留已执行成本")
    return k0_projection(backend, engine)


def _confirmation(manifest, producer, engine, declared, discovery, events, backend):
    scenes = {s["scene_id"]: s for s in manifest["scenes"]}
    original = initial_error(backend)
    register(engine, original)
    declared[original.id] = original
    refined = None
    if discovery is not None:
        register(engine, discovery)
        declared[discovery.id] = discovery
    for query in producer.manifest["queries"]:
        scene = scenes[query["scene_id"]]
        lane = scene["lane"]
        mechanism = {"wrong_wood2": original, "discover_sword": discovery, "verify_wood1": refined,
                     "maintain_stone": declared[INIT_ID]}[lane]
        if mechanism is None or query["predicate"] not in mechanism.p_start:
            events.append(dict(query=query, lane=lane, status="unresolved_no_candidate", cost=0))
            continue
        result = producer.collect(engine, query, mechanism)
        events.append(dict(query=query, lane=lane, mechanism_id=mechanism.id, result=result))
        if result.get("reason") == "physical_execution_failed" or result["status"] == "not_executed":
            raise RuntimeError("确认探针执行故障或超过冻结清单")
        if lane == "wrong_wood2" and refined is None and result.get("physical_verdict", {}).get("outcome") == "FOUND":
            # 只投影公开见证的前后库存。私有证明分支不会传入候选函数。
            trace = producer.entries[result["attempt_id"]]["trace"]["early"]
            candidate = candidate_from_transition(trace["launch"], trace["rows"][-1]["finish"],
                                                  scene["target_item"], backend=backend)
            if candidate is not None:
                refined = candidate
                register(engine, refined, derived_from=original.id)
                declared[refined.id] = refined
    if refined and refined.id in engine.confirmed_mechanism_ids():
        rejects = [engine.propositions[key].status for key, spec in specs(original)
                   if spec["kind"] == "necessity" and spec["subject"] not in {v["subject"] for _, v in specs(refined)}]
        if rejects == ["rejected"]:
            supersede(engine, original, refined)


def _folder(output, root, phase, backend):
    output = Path(output).resolve()
    allowed = ("results", "tmp") if backend == "synthetic" else ("results",)
    if not any(output.is_relative_to(ROOT / name) for name in allowed):
        raise PermissionError("持久执行证据必须存入项目 results")
    folder = output / phase / str(root)
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def _counts(books):
    return {name: dict(ledger.counts) for name, ledger in books.items()}


def _book_outputs(folder, books):
    for name, ledger in books.items():
        write_json(folder / name / "operations.json", ledger.rows)


def _finish(folder, *, root, shard, phase, binding, permit, prerequisite, status, books, elapsed, fault=None):
    files = {str(p.relative_to(folder)): file_sha256(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    index = write_json(folder / "index.json", files)
    payload = dict(schema_version=VERSION, root_seed=root, shard=shard, phase=phase, status=status, fault=fault,
                   backend=binding["backend"], binding_sha256=fingerprint(binding), permit_sha256=fingerprint(permit),
                   prerequisite_sha256=prerequisite, artifact_index_sha256=index, counts=_counts(books),
                   active_wall_seconds=elapsed, parameter_updates=0)
    write_json(folder / "receipt.json", payload)
    return payload


def _backend(vault, factory):
    backend = vault.binding["backend"]
    if backend == "synthetic":
        if factory is None:
            raise PermissionError("合成验证需要明确的隔离工厂")
        return None, factory
    if factory is not None:
        raise PermissionError("正式 worker 不能注入合成工厂")
    from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
    grounder = CrafterPublicGrounder(assume_legal_player_cell=True)
    return grounder, lambda scene, ledger: _NativeTaskRoom(scene, ledger, grounder)


def _run_knowledge_root(vault, output, root, shard, permit, expected, factory):
    binding = vault.binding
    backend = binding["backend"]
    folder = _folder(output, root, "knowledge", backend)
    started = time.perf_counter()
    books, producers, access, tasks, init_events, events, declared = {}, {}, {}, [], [], [], {}
    earlier = engine = None
    fault = None
    phase = "initialization"
    try:
        grounder, task_factory = _backend(vault, factory)
        planner = DeterministicCrafterPlanner(ACTION_NAMES, scope(backend))
        def open_role(role):
            result = vault.open_role(root, role, permit=permit, expected_permit_sha256=expected,
                                     purpose="knowledge", shard=shard)
            access[role] = fingerprint(result)
            return result
        def ledger(role, arm):
            name = book_path(role, arm)
            books[name] = _make_ledger(folder, role, arm, backend, started=started, wall_seconds=1200)
            return books[name]

        init = open_role(phase)
        producer = producer_for(init, ledger=ledger(phase, COMMON), grounder=grounder, synthetic_factory=factory)
        producers[phase] = producer
        earlier = KnowledgeEvolutionV2(statistics(780), scope=scope(backend), authorities=[producer.authority])
        common = _initialize(producer, earlier, backend, init_events)
        for arm in GROUPS[1:]:
            path = folder / "K0" / f"{arm}.json"
            path.parent.mkdir(exist_ok=True)
            write_json(path, common)

        phase = "acquisition"
        acqu = open_role(phase)
        acquisition = {arm: ledger(phase, arm) for arm in GROUPS}
        views = {arm: [] if arm == GROUPS[0] else deepcopy(common) for arm in GROUPS}
        proposals = {}
        for n, scene in enumerate(acqu["scenes"]):
            turn = n % len(GROUPS)
            for arm in GROUPS[turn:] + GROUPS[:turn]:
                result = _task(scene, acquisition[arm], task_factory, planner, views[arm], backend)
                tasks.append(result)
                if arm in {EMPIRICAL, VERIFIED}:
                    candidate = task_candidate(result, scene["target_item"], backend)
                    if arm == EMPIRICAL:
                        empirical_update(views[arm], candidate)
                    else:
                        _proposal(proposals, candidate)

        phase = "confirmation"
        confirm = open_role(phase)
        verifier = producer_for(confirm, ledger=ledger(phase, VERIFIED), grounder=grounder, synthetic_factory=factory)
        producers[phase] = verifier
        engine = KnowledgeEvolutionV2(statistics(2860), scope=scope(backend), authorities=[producer.authority, verifier.authority])
        declared[INIT_ID] = initial_candidate(backend)
        _replay_init(earlier, producer, engine, declared[INIT_ID])
        _confirmation(confirm, verifier, engine, declared, proposals.get("wood_sword"), events, backend)
        views[VERIFIED] = project_verified(common, engine, declared)
        elapsed = time.perf_counter()-started
        if elapsed > 1200:
            raise RuntimeError("知识阶段完成时超过根流壁钟预算")
        write_json(folder / "primary.json", dict(root_seed=root, backend=backend, views=views,
                   common_k0_sha256=fingerprint(common), declared=[_dto(m) for m in declared.values()],
                   knowledge_frozen=True, final_payload_accessed=False))
    except Exception as exc:
        fault = dict(phase=phase, error_type=type(exc).__name__)
    _book_outputs(folder, books)
    for role, producer in producers.items():
        write_json(folder / (role + "-probe-archive.json"), producer.archive())
    write_json(folder / "tasks.json", tasks)
    write_json(folder / "initialization-events.json", init_events)
    write_json(folder / "confirmation-events.json", events)
    write_json(folder / "access.json", access)
    if earlier is not None:
        write_json(folder / "initial-core.json", earlier.to_dict())
    if engine is not None:
        write_json(folder / "knowledge-core.json", engine.to_dict())
    return _finish(folder, root=root, shard=shard, phase="knowledge", binding=binding, permit=permit, prerequisite=None,
                   status="technical_fault" if fault else "sealed", books=books, elapsed=time.perf_counter()-started, fault=fault)


def _roots_for(vault, shard):
    return [s for s in ROOT_SEEDS if vault.roots[s]["shard"] == shard]


def run_knowledge_shard(vault, output, shard, *, permit, expected_permit_sha256, synthetic_factory=None):
    check_runtime()
    vault.check_permit(permit, expected_permit_sha256, "knowledge", shard)
    if (vault.binding["backend"] == "synthetic") != (synthetic_factory is not None):
        raise PermissionError("执行工厂与绑定后端不一致")
    return [_run_knowledge_root(vault, output, root, shard, permit, expected_permit_sha256, synthetic_factory)
            for root in _roots_for(vault, shard)]


def _preseal(seal, expected, binding, phase):
    if fingerprint(seal) != expected or seal.get("schema_version") != VERSION or seal.get("phase") != phase:
        raise PermissionError("上一阶段封存与独立 SHA 不符")
    if seal.get("binding_sha256") != fingerprint(binding) or set(seal["roots"]) != {str(s) for s in ROOT_SEEDS}:
        raise PermissionError("必须保留全部30根流的终止记录")
    for key, value in seal["roots"].items():
        statuses = {"sealed", "technical_fault"} if phase == "knowledge" else {"sealed", "technical_fault", "blocked_by_knowledge_fault"}
        if value["status"] not in statuses or value["shard"] != (int(key)-ROOT_SEEDS[0]) % 4:
            raise ValueError("封存根流状态或分片错误")


def _own_receipt(output, phase, root, seal_entry):
    folder = Path(output).resolve() / phase / str(root)
    if folder.resolve() != folder or file_sha256(folder / "receipt.json") != seal_entry["receipt_sha256"]:
        raise PermissionError("根流回执被替换")
    receipt = load(folder / "receipt.json")
    if (receipt["root_seed"] != root or receipt["phase"] != phase or receipt["status"] != seal_entry["status"]
            or receipt["shard"] != seal_entry["shard"] or file_sha256(folder / "index.json") != receipt["artifact_index_sha256"]):
        raise ValueError("封存回执和根流文件索引不符")
    return folder, receipt, load(folder / "index.json")


def run_final_shard(vault, output, shard, *, permit, expected_permit_sha256, knowledge_seal,
                    expected_knowledge_seal_sha256, synthetic_factory=None):
    check_runtime()
    binding, backend = vault.binding, vault.binding["backend"]
    _preseal(knowledge_seal, expected_knowledge_seal_sha256, binding, "knowledge")
    vault.check_permit(permit, expected_permit_sha256, "final", shard, expected_knowledge_seal_sha256)
    if (backend == "synthetic") != (synthetic_factory is not None):
        raise PermissionError("终局工厂与绑定后端不一致")
    receipts = []
    for root in _roots_for(vault, shard):
        source, prior, index = _own_receipt(output, "knowledge", root, knowledge_seal["roots"][str(root)])
        if prior["binding_sha256"] != fingerprint(binding):
            raise PermissionError("知识快照来自其他绑定")
        folder = _folder(output, root, "final", backend)
        books, tasks, fault, access = {}, [], None, None
        status = "blocked_by_knowledge_fault" if prior["status"] == "technical_fault" else "sealed"
        started = time.perf_counter()
        if status == "sealed":
            try:
                if file_sha256(source / "primary.json") != index["primary.json"]:
                    raise PermissionError("主终点输入已变更")
                frozen = load(source / "primary.json")
                if frozen["knowledge_frozen"] is not True or frozen["final_payload_accessed"] is not False:
                    raise PermissionError("终局开启前必须封存知识")
                allowance = 1200-prior["active_wall_seconds"]
                if allowance <= 0:
                    raise RuntimeError("根流壁钟不足")
                manifest = vault.open_role(root, "final_downstream", permit=permit, expected_permit_sha256=expected_permit_sha256,
                    purpose="final", shard=shard, seal_sha256=expected_knowledge_seal_sha256)
                access = fingerprint(manifest)
                grounder, factory = _backend(vault, synthetic_factory)
                local_materials = RgbLocalMaterials(grounder) if backend == "native" else lambda rgb: rgb
                planner = CompositionPlannerV1(local_materials)
                for arm in GROUPS:
                    name = book_path("final_downstream", arm)
                    books[name] = _make_ledger(folder, "final_downstream", arm, backend, started=started, wall_seconds=allowance)
                for n, scene in enumerate(manifest["scenes"]):
                    turn = n % len(GROUPS)
                    for arm in GROUPS[turn:] + GROUPS[:turn]:
                        tasks.append(_task(scene, books[book_path("final_downstream", arm)], factory,
                                           planner, frozen["views"][arm], backend))
                if fingerprint(frozen) != file_sha256(source / "primary.json") or time.perf_counter()-started > allowance:
                    raise ValueError("主终点输入改变或超过总活动壁钟")
            except Exception as exc:
                status, fault = "technical_fault", dict(phase="final_downstream", error_type=type(exc).__name__)
        _book_outputs(folder, books)
        write_json(folder / "tasks.json", tasks)
        write_json(folder / "access.json", {"final_downstream": access, "primary_sha256": index.get("primary.json")})
        receipts.append(_finish(folder, root=root, shard=shard, phase="final", binding=binding, permit=permit,
            prerequisite=expected_knowledge_seal_sha256, status=status, books=books, elapsed=time.perf_counter()-started, fault=fault))
    return receipts


def seal_stage(output, binding, phase, *, knowledge_seal_sha256=None):
    """协调进程只读取终止回执。缺失根流禁止开启后续全局阶段。"""
    if phase not in {"knowledge", "final"} or (phase == "knowledge") != (knowledge_seal_sha256 is None):
        raise ValueError("阶段封存参数不符")
    roots = {}
    for root in ROOT_SEEDS:
        path = Path(output).resolve() / phase / str(root) / "receipt.json"
        if not path.is_file():
            raise PermissionError(f"根流 {root} 未产生终止回执")
        row = load(path)
        if (row["root_seed"] != root or row["phase"] != phase or row["backend"] != binding["backend"]
                or row["binding_sha256"] != fingerprint(binding) or row["prerequisite_sha256"] != knowledge_seal_sha256):
            raise ValueError("收到其他阶段/绑定的根流回执")
        roots[str(root)] = dict(receipt_sha256=file_sha256(path), shard=row["shard"], status=row["status"])
    seal = dict(schema_version=VERSION, phase=phase, roots=roots, binding_sha256=fingerprint(binding),
                prerequisite_sha256=knowledge_seal_sha256)
    sha = fingerprint(seal)
    _preseal(seal, sha, binding, phase)
    write_json(Path(output) / f"{phase}-seal.json", seal)
    return seal, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--closure", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--expected-binding-sha256", required=True)
    parser.add_argument("--phase", choices=("knowledge", "final", "seal-knowledge", "seal-final"), required=True)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--permit", type=Path)
    parser.add_argument("--expected-permit-sha256")
    parser.add_argument("--expected-knowledge-seal-sha256")
    args = parser.parse_args()
    binding = load(args.binding)
    vault = RoleVault(args.manifests, binding=binding, expected_binding_sha256=args.expected_binding_sha256,
                      prepared=load(args.closure))
    if args.phase.startswith("seal-"):
        _, sha = seal_stage(args.output, binding, args.phase.removeprefix("seal-"),
                            knowledge_seal_sha256=args.expected_knowledge_seal_sha256)
        print(json.dumps(dict(seal_sha256=sha)))
        return
    if not args.permit or not args.expected_permit_sha256 or args.shard is None:
        parser.error("worker 必须显式指定分片、permit 与预期 SHA")
    fields = dict(permit=load(args.permit), expected_permit_sha256=args.expected_permit_sha256)
    if args.phase == "knowledge":
        rows = run_knowledge_shard(vault, args.output, args.shard, **fields)
    else:
        rows = run_final_shard(vault, args.output, args.shard, knowledge_seal=load(args.output / "knowledge-seal.json"),
                               expected_knowledge_seal_sha256=args.expected_knowledge_seal_sha256, **fields)
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
