"""五根种子开发校准：非同构房间、受控生产者与原生 v2 成本/恢复。

私有布局只用于世界构造及独立审计；候选生成只读取公开库存/邻近转移。
历史 v6/controlled_probe_v2 不改字节，通过版本化子类接续其认证接口。
"""
from __future__ import annotations

from collections import Counter, deque
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import random
import time

from experiments.crafter_knowledge_authority_v6 import (
    ROOT, SOURCE_PATHS, CrafterKnowledgeAuthorityV6, LAYOUTS, _FactRecordingExecutor,
    claim_specs, file_sha256, make_development_binding, mechanism_dto, mechanism_statement,
)
from experiments.crafter_knowledge_controlled_probe_v2 import (
    ACTION_NAMES, SCOPE, TARGETS, ControlledWorld, ExecutionLedger, PublicPrimitiveExecutor,
    run_probe, validate_intervention, validate_scene,
)
from experiments.crafter_knowledge_evolution_runner_v6 import CrafterKnowledgeEvolutionRunnerV6
from experiments.crafter_knowledge_protocol_v1 import PUBLIC_ITEMS, public_packet
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import (
    EvidenceAuthorityV2, EvidenceSourceV2, PublicEvidenceSchemaV2, canonical, fingerprint,
)
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2
from src.knowledge.statistics_v2 import INTERVAL_METHOD

VERSION = "crafter_knowledge_variance_v7"
GROUPS = ("no_knowledge", "static_initial", "empirical_unverified", "verified_evolution")
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
TARGET_ORDER = ("wood_sword", "wood_pickaxe", "stone_pickaxe")
CONFIG = "configs/crafter_knowledge_development_variance_v7.json"
NEW_SOURCES = (
    CONFIG, "configs/crafter_knowledge_development_variance_candidate_v6.json",
    "experiments/crafter_knowledge_deterministic_planner_v2.py",
    "experiments/crafter_knowledge_variance_v7.py",
    "experiments/run_crafter_knowledge_variance_v7.py",
    "experiments/audit_crafter_knowledge_variance_v7.py",
    "tests/test_crafter_knowledge_variance_v7.py",
)


def write_json(path, value):
    """只创建新证据；显式 JSON 化 tuple，不保留 RGB/原生对象。"""
    payload = canonical(json.loads(json.dumps(value, allow_nan=False))).encode()
    with Path(path).open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    return file_sha256(path)


def public_facts(packet):
    return deepcopy({"inventory": packet["inventory"], "nearby": packet["nearby"]})


def public_assignment_held(intervention, steps):
    if len(steps) < 3:
        return False
    for row in [steps[1], *steps[3:]]:
        facts = row["facts"]
        if intervention["kind"] == "table_nearby":
            if facts["nearby"].get("table") is not False:
                return False
        else:
            value = facts["inventory"].get(intervention["item"])
            if type(value) is not int or not 0 <= value <= intervention["value"]:
                return False
    return True


def statistics(budget):
    return dict(n_min=10, alpha_0=1., beta_0=1., confidence=.95,
                tau_confirm=.8, tau_reject=.2, interval_method=INTERVAL_METHOD,
                budget=budget, budget_unit="env_step")


def mechanism(key, target, wood=1, stone=0, *, status="candidate"):
    parents = [dict(name="inventory_at_least", item="wood", threshold=wood),
               dict(name="nearby", object="table")]
    if stone:
        parents.append(dict(name="inventory_at_least", item="stone", threshold=stone))
    return Mechanism(key, parents, [], dict(name="inventory_at_least", item=target, threshold=1),
                     deepcopy(SCOPE), cognitive_status=status)


def initial_knowledge():
    # 实验提供的相同 K0 标签，含显式错误注入；不冒充 v2 合法确认。
    return [mechanism("prior_wrong_pickaxe_wood2", "wood_pickaxe", 2, status="confirmed"),
            mechanism("prior_correct_stone_pickaxe", "stone_pickaxe", 1, 1, status="confirmed")]


def candidate_from_public(before, after, target):
    if (before["inventory"].get(target) != 0 or after["inventory"].get(target, 0) < 1
            or before["nearby"].get("table") is not True):
        return None
    wood = before["inventory"].get("wood")
    if type(wood) is not int or wood not in (1, 2, 3):
        return None
    bstone, astone = before["inventory"].get("stone"), after["inventory"].get("stone")
    stone = bstone if type(bstone) is int and type(astone) is int and astone < bstone else 0
    if stone not in (0, 1, 2, 3):
        return None
    return mechanism(f"public_{target}_wood{wood}_stone{stone}", target, wood, stone)


def connected_vertices(materials):
    vertices = {(x, y) for x in range(9) for y in range(9)
                if materials[x][y] in {"grass", "sand", "path"}}
    seen, queue = {(4, 4)}, deque([(4, 4)])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS:
            cell = x + dx, y + dy
            if cell in vertices and cell not in seen:
                seen.add(cell)
                queue.append(cell)
    return vertices, seen


def room_layout(root_seed, root_index, scene):
    """五个事前结构层：外圈障碍数1..5；各层内部独立种子随机布局。"""
    if type(root_index) is not int or root_index not in range(5):
        raise ValueError("固定五层开发总体")
    rng = random.Random(f"v7-room:{root_seed}:{scene['scene_id']}")
    candidates = [(x, y) for x in range(1, 8) for y in range(1, 8)
                  if max(abs(x - 4), abs(y - 4)) == 3]
    for _ in range(64):
        materials = [["stone" if x in {0, 8} or y in {0, 8} else "grass"
                      for y in range(9)] for x in range(9)]
        for x, y in rng.sample(candidates, root_index + 1):
            materials[x][y] = "stone"
        dx, dy = scene["table_offset"]
        materials[4 + dx][4 + dy] = "table"
        materials[4 + 2 * dx][4 + 2 * dy] = "stone"
        vertices, seen = connected_vertices(materials)
        if vertices == seen:
            return materials
    raise RuntimeError("事前连通布局生成失败，停止；不读取实验结果选场景")


def generate_manifest(roots):
    if roots != [2026120201, 2026120202, 2026120203, 2026120204, 2026120205]:
        raise ValueError("根种子清单不得更换")
    result = dict(schema_version=VERSION, role="development", roots=[],
                  confirmation="sealed_not_materialized", final_downstream="sealed_not_materialized")
    for ordinal, root in enumerate(roots):
        scenes, rooms, queries = [], {}, []
        stages = [("initialization", "stone_pickaxe", i, False) for i in range(13)]
        stages += [("acquisition", target, i, False) for i in range(13) for target in TARGET_ORDER]
        stages += [("bridge", "wood_pickaxe", i, True) for i in range(13)]
        stages += [("use_check", target, i, False) for target in TARGET_ORDER for i in range(4)]
        for stage, target, index, bridge in stages:
            name = f"v7:{root}:{stage}:{target}:{index}"
            scene = dict(scene_id=name, base_world_id=name + ":base", role="development",
                         seed=int(fingerprint(name)[:8], 16) % (2**31 - 1), target_item=target,
                         development_stage=stage, context_index=index,
                         table_offset=list(DIRECTIONS[index % 4]), player_facing=list(DIRECTIONS[(index // 4) % 4]),
                         initial_inventory=dict(wood=2 if bridge else 1, stone=2 if stage == "use_check" else 1,
                                                food=4 + ordinal, drink=9, energy=9, health=9,
                                                wood_sword=0, wood_pickaxe=0, stone_pickaxe=0))
            validate_scene(scene)
            scenes.append(scene)
            rooms[name] = room_layout(root, ordinal, scene)
            if stage in {"initialization", "acquisition"}:
                interventions = [dict(kind="inventory", item="wood", value=0), dict(kind="table_nearby")]
                if target == "stone_pickaxe":
                    interventions.append(dict(kind="inventory", item="stone", value=0))
            elif stage == "bridge":
                interventions = [dict(kind="inventory", item="wood", value=1)]
            else:
                interventions = []
            queries.extend(dict(scene_id=name, intervention=i) for i in interventions)
        result["roots"].append(dict(root_seed=root, room_stratum=ordinal, scenes=scenes, rooms=rooms, probes=queries))
    audit_generated_manifest(result)
    return result


def audit_generated_manifest(manifest):
    if manifest.get("role") != "development" or len(manifest["roots"]) != 5:
        raise PermissionError("仅五根种子 development")
    all_ids, all_seeds, public_hashes, vertex_counts = [], [], [], []
    by_coordinate = {}
    for ordinal, root in enumerate(manifest["roots"]):
        if root["room_stratum"] != ordinal:
            raise ValueError("房间层身份不匹配")
        for scene in root["scenes"]:
            validate_scene(scene)
            name = scene["scene_id"]
            materials = root["rooms"][name]
            if materials != room_layout(root["root_seed"], ordinal, scene):
                raise ValueError("房间与冻结生成规则不同")
            vertices, seen = connected_vertices(materials)
            if vertices != seen or len(vertices) != 46 - ordinal:
                raise ValueError("房间连通性/图顶点数不符")
            key = (scene["development_stage"], scene["target_item"], scene["context_index"])
            by_coordinate.setdefault(key, []).append(len(vertices))
            all_ids += [name, scene["base_world_id"]]
            all_seeds.append(scene["seed"])
        anchor = root["scenes"][0]
        public_hashes.append(fingerprint(anchor["initial_inventory"]))
        vertex_counts.append(len(connected_vertices(root["rooms"][anchor["scene_id"]])[0]))
        if len(root["scenes"]) != 77 or len(root["probes"]) != 143:
            raise ValueError("场景/探针数与事前包络不符")
    if (len(set(all_ids)) != len(all_ids) or len(set(all_seeds)) != len(all_seeds)
            or len(set(public_hashes)) != 5 or any(len(set(values)) != 5 for values in by_coordinate.values())):
        raise ValueError("根种子初态/布局重复或来源碰撞")
    return dict(passed=True, roots=5, corresponding_scene_families=len(by_coordinate),
                rooted_walkable_vertex_counts=vertex_counts, public_inventory_hashes=public_hashes,
                nonisomorphism_proof="different graph vertex counts for every corresponding scene; connected walkable graphs",
                population="five prespecified structural strata; not an IID sample of natural Crafter")


def bound_sources():
    paths = [ROOT / p for p in (*SOURCE_PATHS, *NEW_SOURCES)]
    spec = importlib.util.find_spec("crafter")
    if spec is None:
        raise RuntimeError("Crafter 未安装")
    package = Path(spec.origin).parent
    paths += sorted(package.glob("*.py")) + sorted((package / "assets").glob("*.png"))
    for pattern in ("*.yaml", "*.yml", "*.json"):
        paths += sorted(package.glob(pattern))  # 仅哈希绑定，不向候选生成器读取内容。
    return {str(p.resolve()): file_sha256(p) for p in paths}


def verify_sources(sources):
    if any(file_sha256(path) != sha for path, sha in sources.items()):
        raise RuntimeError("冻结源码/素材改变，停止并保留现场")


@contextmanager
def native_world_reset_counter():
    """单线程可信侧旁路计数，恢复原方法；不改变 reset 参数/返回值。"""
    from crafter import engine
    original = engine.World.reset
    result = {"calls": 0}
    def counted(world, *args, **kwargs):
        result["calls"] += 1
        return original(world, *args, **kwargs)
    engine.World.reset = counted
    try:
        yield result
    finally:
        engine.World.reset = original


class GlobalBudget:
    def __init__(self, limits, wall_seconds):
        self.limits, self.counts = dict(limits), Counter()
        self.started, self.wall_seconds = time.perf_counter(), wall_seconds

    def check(self):
        if time.perf_counter() - self.started > self.wall_seconds:
            raise RuntimeError("五种子总壁钟预算耗尽")

    def admit(self, kind, amount=1):
        self.check()
        if self.counts[kind] + amount > self.limits[kind]:
            raise RuntimeError("五种子总物理预算耗尽：" + kind)


class BoundedLedgerV7(ExecutionLedger):
    def __init__(self, limits, output, frames, global_budget, wall_seconds):
        super().__init__(limits, output, frames)
        self.global_budget, self.started, self.wall_seconds = global_budget, time.perf_counter(), wall_seconds

    def reserve(self, **amounts):
        self.global_budget.check()
        if time.perf_counter() - self.started > self.wall_seconds:
            raise RuntimeError("根种子壁钟预算耗尽")
        for kind, amount in amounts.items():
            self.global_budget.admit(kind, amount)
            if self.counts.get(kind, 0) + amount > self.limits[kind]:
                raise RuntimeError("根种子物理预算不足：" + kind)

    def begin(self, kind, scene_id, **metadata):
        self.reserve(**{kind: 1})
        row = super().begin(kind, scene_id, **metadata)
        self.global_budget.counts[kind] += 1
        return row


class VariedControlledWorldV7(ControlledWorld):
    """只在适配器侧构造不同房间；执行和克隆沿用原生固定执行实现。"""
    def __init__(self, scene, ledger, grounder, executor, *, materials, setup_dir, intervention=None):
        validate_scene(scene)
        if intervention is not None:
            validate_intervention(intervention)
        import crafter
        from crafter import objects
        self.scene, self.ledger, self.grounder, self.executor = deepcopy(scene), ledger, grounder, executor
        sid = scene["scene_id"]
        construction = ledger.begin("construct", sid)
        started = time.perf_counter()
        with native_world_reset_counter() as constructor_resets:
            self._native = crafter.Env(area=(9, 9), seed=scene["seed"], reward=False, length=32)
        if tuple(self._native.action_names) != ACTION_NAMES:
            raise ValueError("原生公开动作集合改变")
        ledger.finish(construction, started, internal_native_constructor_world_resets=constructor_resets["calls"])
        reset = ledger.begin("reset", sid)
        started = time.perf_counter()
        with native_world_reset_counter() as explicit_resets:
            self._native.reset()
        ledger.finish(reset, started, internal_world_reset_calls=explicit_resets["calls"])
        rebuild = ledger.begin("controlled_rebuild", sid)
        started = time.perf_counter()
        world = self._native._world
        with native_world_reset_counter() as controlled_resets:
            world.reset(seed=scene["seed"])
        for x in range(9):
            for y in range(9):
                world[(x, y)] = materials[x][y]
        player = objects.Player(world, (4, 4))
        player.facing = tuple(scene["player_facing"])
        for item, value in scene["initial_inventory"].items():
            player.inventory[item] = value
        world.add(player)
        self._native._player, self._native._last_health = player, player.health
        dx, dy = scene["table_offset"]
        self._near, self._far = (4 + dx, 4 + dy), (4 + 2 * dx, 4 + 2 * dy)
        if intervention:
            if intervention["kind"] == "inventory":
                player.inventory[intervention["item"]] = intervention["value"]
            else:
                world[self._near], world[self._far] = "stone", "table"
        self._native._update_time()
        self._done = False
        self._public = public_packet(self._native._obs(), {})
        self._with_facts()
        ledger.finish(rebuild, started, initial_time_updates=1,
                      internal_world_reset_calls=controlled_resets["calls"], layout_sha256=fingerprint(materials))
        write_json(Path(setup_dir) / (construction["attempt_id"] + ".json"), dict(
            role="development", scene_id=sid, construction_attempt=construction["attempt_id"],
            intervention=intervention, intended_layout_sha256=fingerprint(materials),
            actual_setup=self._audit_signature()))


class CrafterAuthorityV7(CrafterKnowledgeAuthorityV6):
    def __init__(self, binding, *, overlay, expected_overlay_sha256, expected_manifest_sha256,
                 ledger=None, setup_dir=None, grounder=None):
        if overlay.get("role") != "development" or fingerprint(overlay) != expected_overlay_sha256:
            raise PermissionError("独立 v7 开发绑定必需")
        verify_sources(overlay["source_sha256"])
        super().__init__(binding, expected_manifest_sha256=expected_manifest_sha256, ledger=ledger)
        self.overlay, self.setup_dir, self.grounder = deepcopy(overlay), setup_dir, grounder
        source = self.authority.source
        source["manifest_sha256"] = fingerprint(dict(v6=binding, v7=overlay))
        source["verifier_sha256"] = fingerprint(overlay["source_sha256"])
        self.authority = EvidenceAuthorityV2(EvidenceSourceV2(**source), PublicEvidenceSchemaV2(LAYOUTS),
            self._resolve_evidence, attempt_resolver=self._resolve_attempt)

    def execute_probe(self, scene_id, intervention):
        verify_sources(self.overlay["source_sha256"])
        if dict(scene_id=scene_id, intervention=intervention) not in self.binding["probes"]:
            raise PermissionError("探针不在事前清单")
        if self._ledger is None:
            raise PermissionError("只读恢复不执行环境")
        self._ledger.reserve(env_step=20, reset=2, construct=2, controlled_rebuild=2, clone=17, probe=1)
        scene = next(s for s in self.binding["scenes"] if s["scene_id"] == scene_id)
        start, recorder = len(self._ledger.rows), _FactRecordingExecutor()
        certificate, failure = None, None
        def factory(scene, ledger, grounder, executor, *, intervention=None):
            return VariedControlledWorldV7(scene, ledger, grounder, executor,
                materials=self.overlay["rooms"][scene_id], setup_dir=self.setup_dir, intervention=intervention)
        try:
            certificate = run_probe(scene, intervention, ledger=self._ledger, grounder=self.grounder,
                                    executor=recorder, world_factory=factory)
        except Exception as exc:
            failure = type(exc).__name__
        return self._capture(scene, intervention, self._ledger.rows[start:], recorder.steps, certificate, failure)

    def verified_evidence(self, attempt_id, mechanism):
        entry = self._entries[attempt_id]
        if entry["failure"] is None and entry["certificate"] is not None:
            if not public_assignment_held(entry["intervention"], entry["public_steps"]):
                return None, "whole_window_assignment_not_held"
        return super().verified_evidence(attempt_id, mechanism)

    @classmethod
    def restore_readonly(cls, binding, overlay, archive, *, expected_archive_sha256):
        base = CrafterKnowledgeAuthorityV6.from_receipt_archive(binding, archive,
            expected_manifest_sha256=fingerprint(binding), expected_archive_sha256=expected_archive_sha256)
        obj = cls(binding, overlay=overlay, expected_overlay_sha256=fingerprint(overlay),
                  expected_manifest_sha256=fingerprint(binding))
        # v6 独立回执已重新导出核对；重新绑定 v7 源码/布局及新的 issuer。
        obj._entries, obj._contexts, obj._evidence = deepcopy(base._entries), deepcopy(base._contexts), deepcopy(base._evidence)
        return obj


class TaskReceiptsV7:
    """普通任务独立成本回执；不提供机制证据签发。"""
    def __init__(self, run_id, overlay, rows=None):
        if overlay.get("role") != "development":
            raise PermissionError("普通任务也只能来自 development")
        verify_sources(overlay["source_sha256"])
        self.rows = deepcopy(rows or {})
        source = EvidenceSourceV2("crafter-v7-task:" + run_id, VERSION, "development", False,
            deepcopy(SCOPE), fingerprint(overlay), fingerprint(overlay["source_sha256"]))
        def no_evidence(key):
            raise PermissionError("普通任务只登记成本，不能签发机制证据")
        self.authority = EvidenceAuthorityV2(source, PublicEvidenceSchemaV2(LAYOUTS), no_evidence,
                                            attempt_resolver=lambda key: deepcopy(self.rows[key]["receipt"]))

    def capture(self, scene, ledger_rows):
        if not ledger_rows or ledger_rows[0]["kind"] != "construct":
            raise ValueError("普通任务缺少独立物理起点")
        if any(r["role"] != "development" or r["scene_id"] != scene["scene_id"] for r in ledger_rows):
            raise ValueError("普通任务物理账本混杂")
        source = self.authority.source
        key = source["producer"] + ":" + ledger_rows[0]["attempt_id"]
        receipt = dict(producer=source["producer"], source_version=VERSION, attempt_id=key,
            pair_id="task:" + fingerprint(scene["scene_id"]), base_world_id=scene["base_world_id"],
            role="development", scope=deepcopy(SCOPE), executed=True,
            cost=sum(r["kind"] == "env_step" for r in ledger_rows))
        if key in self.rows:
            raise ValueError("重复普通任务物理身份")
        self.rows[key] = dict(receipt=receipt, ledger_rows=deepcopy(ledger_rows))
        return self.authority.certify_attempt(receipt)


class RunnerV7(CrafterKnowledgeEvolutionRunnerV6):
    def __init__(self, producer, task_receipts, budget):
        super().__init__(producer, statistics(budget))
        self.task_receipts = task_receipts
        self.evolution = KnowledgeEvolutionV2(statistics(budget), scope=SCOPE,
            authorities=[producer.authority, task_receipts.authority])

    def register_public_transition(self, before, after, target):
        candidate = candidate_from_public(before, after, target)
        if candidate is None:
            return None
        semantic = fingerprint(mechanism_statement(candidate))
        if any(fingerprint(mechanism_statement(Mechanism(**m))) == semantic for m in self.mechanisms.values()):
            return None
        self.register_mechanism(candidate)
        return mechanism_dto(candidate)

    def record_task(self, scene, rows):
        receipt = self.task_receipts.capture(scene, rows)
        cost = self.evolution.record_attempt(receipt)
        return self._event(receipt.to_dict()["attempt_id"], "pending", "ordinary_execution_only",
                           charged_cost=cost["charged_cost"])

    def to_dict(self):
        return dict(schema_version=VERSION, knowledge_evolution=self.evolution.to_dict(),
                    mechanisms=deepcopy(self.mechanisms), events=deepcopy(self.events))

    def knowledge_view(self, group):
        if group == "no_knowledge":
            return None
        baseline = initial_knowledge()
        if group == "static_initial":
            return baseline
        keys = (list(self.mechanisms) if group == "empirical_unverified"
                else self.evolution.confirmed_mechanism_ids())
        baseline_ids = {m.id for m in baseline}
        return baseline + [(replace(Mechanism(**self.mechanisms[key]), cognitive_status="confirmed")
                            if group == "verified_evolution" else Mechanism(**self.mechanisms[key]))
                           for key in keys if key not in baseline_ids]
