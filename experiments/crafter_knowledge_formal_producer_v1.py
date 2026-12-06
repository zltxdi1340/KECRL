"""受控原生原子制作的时序取证与 K0 初始化。

可信适配器在一次原生制作内部观察目标库存首次写入，并在该写入前执行
单条件解除。只认证启动到首次提交的有限范围，不签发一般性的保持命题。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import time

from experiments.crafter_knowledge_authority_v6 import predicate_subject
from experiments.crafter_knowledge_controlled_probe_v2 import (
    ACTION_NAMES, ControlledWorld, ExecutionLedger, PublicPrimitiveExecutor,
    canonical_hash, compare_intervention,
)
from experiments.crafter_knowledge_formal_scenes_v1 import PARTITIONS, TARGETS, validate_scene
from experiments.crafter_knowledge_protocol_v1 import public_packet
from experiments.crafter_knowledge_variance_v7 import (
    ROOT, candidate_from_public, file_sha256, native_world_reset_counter,
    public_facts, statistics, verify_sources, write_json,
)
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import (
    VERSION as EVIDENCE_VERSION, EvidenceAuthorityV2, EvidenceSourceV2,
    PublicEvidenceSchemaV2, canonical, digest, fingerprint,
)
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2
from src.knowledge.statistics_v2 import identifier


VERSION = "crafter_atomic_producer_v1"
INIT_ID = "K0_stone_pickaxe"
REACH = "reachability"
STRUCTURAL = "structural"
TEMPORAL = "temporal"
MAX_STEPS = 3 + len(ACTION_NAMES)
MAX_CLONES = 3 + len(ACTION_NAMES)
KINDS = {"construct", "reset", "controlled_rebuild", "env_step", "clone", "probe"}
COUNT_ITEMS = ("wood", "stone", "wood_pickaxe", "stone_pickaxe", "wood_sword")
FACTS = {"inventory": {item: "count" for item in COUNT_ITEMS}, "nearby": {"table": "flag"}}
SCHEMA = {
    "before_state": FACTS, "after_state": FACTS,
    "public_observation": {"control": FACTS, "comparison_sha256": "sha256", "physical_sha256": "sha256"},
}


def scope(backend):
    if backend not in {"native", "synthetic"}:
        raise ValueError("需要显式原生或合成来源")
    return dict(environment="crafter", version="1.8.3", regime="controlled_atomic_craft_v1",
                timing="launch_to_first_inventory_commit", window_steps=1, backend=backend)


def inventory(item, threshold=1):
    return dict(name="inventory_at_least", item=item, threshold=threshold)


TABLE = {"name": "nearby", "object": "table"}


def relation(key, target, *, wood=1, stone=0, backend="native"):
    parents = [inventory("wood", wood), dict(TABLE)]
    if stone:
        parents.append(inventory("stone", stone))
    return Mechanism(key, parents, [], inventory(target), scope(backend),
                     reference_time={"window_steps": 1}, cognitive_status="candidate")


def initial_candidate(backend="native"):
    return relation(INIT_ID, "stone_pickaxe", stone=1, backend=backend)


def initial_error(backend="native"):
    return relation("K0_injected_wood2", "wood_pickaxe", wood=2, backend=backend)


def _statement(mechanism):
    target = mechanism.target.get("item")
    environment = dict(mechanism.applicability_scope)
    if (target not in TARGETS or mechanism.target != inventory(target) or mechanism.p_hold
            or mechanism.reference_time != {"window_steps": 1} or environment != scope(environment.get("backend"))):
        raise ValueError("仅支持冻结原子制作机制及其时序范围")
    parents = [dict(p) for p in mechanism.p_start]
    functions = {(p.get("name"), p.get("item", p.get("object"))) for p in parents}
    if not parents or len(functions) != len(parents):
        raise ValueError("需要非空、不重复的起始条件")
    for parent in parents:
        _intervention(parent)
    return dict(target=dict(mechanism.target), p_start=sorted(parents, key=canonical), p_hold=[],
                scope=environment, reference_time=mechanism.reference_time)


def specs(mechanism):
    statement = _statement(mechanism)
    common = dict(target_id="capability:" + fingerprint(statement["target"]),
                  mechanism_context_sha256=fingerprint(statement))
    yield mechanism.id + ":reach", dict(kind=REACH, subject=None, **common)
    for parent in statement["p_start"]:
        subject = predicate_subject(parent)
        for kind in ("necessity", "start_role"):
            yield f"{mechanism.id}:{kind}:{subject.removeprefix('predicate:')}", dict(kind=kind, subject=subject, **common)


def register(engine, mechanism, *, derived_from=None):
    claims = list(specs(mechanism))
    if mechanism.id in engine.mechanisms or any(key in engine.claims for key, _ in claims):
        raise ValueError("关系或原子身份已经注册")
    if derived_from is not None and derived_from not in engine.mechanisms:
        raise ValueError("派生关系缺少已注册父项")
    for key, claim in claims:
        engine.register_claim(key, **claim)
    engine.register_mechanism(mechanism.id, [key for key, _ in claims], derived_from=derived_from)


def candidate_from_transition(before, after, target, *, backend="native"):
    candidate = candidate_from_public(before, after, target)
    if candidate is None:
        return None
    return replace(candidate, applicability_scope=scope(backend), reference_time={"window_steps": 1})


def supersede(engine, old, new):
    """仅使用原生谱系扩展日志，并由检索投影解释 supersede。"""
    before, after = _statement(old), _statement(new)
    fields = ("scope", "target", "reference_time", "p_hold")
    old_only = [p for p in before["p_start"] if p not in after["p_start"]]
    new_only = [p for p in after["p_start"] if p not in before["p_start"]]
    if (any(before[k] != after[k] for k in fields) or len(old_only) != 1 or len(new_only) != 1
            or old_only[0].get("name") != "inventory_at_least"
            or new_only[0].get("name") != "inventory_at_least"
            or old_only[0]["item"] != new_only[0]["item"]
            or old_only[0]["threshold"] <= new_only[0]["threshold"]):
        raise ValueError("只替换同范围内经验证的单一放宽阈值")
    subject = predicate_subject(old_only[0])
    rejected = [key for key, claim in specs(old) if claim["kind"] == "necessity" and claim["subject"] == subject]
    if (engine.lineage.get(new.id, {}).get("derived_from") != old.id
            or new.id not in engine.confirmed_mechanism_ids()
            or any(engine.propositions[key].status != "rejected" for key in rejected)
            or any(row["kind"] == "supersede" and row["parent_id"] == old.id for row in engine.extension_history)):
        raise ValueError("派生条目须已确认，旧阈值须达到合法结构拒绝门")
    engine.append_extension_history(dict(event_id="supersede:" + fingerprint([old.id, new.id]),
                                        kind="supersede", parent_id=old.id, child_id=new.id))


def current_confirmed(engine, statements):
    retired = {e["parent_id"] for e in engine.extension_history if e["kind"] == "supersede"}
    return [replace(statements[key], cognitive_status="confirmed")
            for key in engine.confirmed_mechanism_ids() if key in statements and key not in retired]


def _intervention(predicate):
    if predicate == TABLE:
        return {"kind": "table_nearby"}
    if (set(predicate) == {"name", "item", "threshold"} and predicate["name"] == "inventory_at_least"
            and predicate["item"] in {"wood", "stone"} and type(predicate["threshold"]) is int
            and 1 <= predicate["threshold"] <= 2):
        return dict(kind="inventory", item=predicate["item"], value=predicate["threshold"] - 1)
    raise ValueError("消融仅允许一个冻结库存阈值或工作台邻近")


def _predicate_value(facts, predicate):
    if predicate == TABLE:
        table = facts["nearby"].get("table")
        return table if type(table) is bool else None
    amount = facts["inventory"].get(predicate["item"])
    return amount >= predicate["threshold"] if type(amount) is int else None


def requests(scene, mechanism):
    return [dict(scene_id=scene["scene_id"], predicate=parent) for parent in _statement(mechanism)["p_start"]]


def native_source_hashes():
    files = [
        Path(__file__), Path(__file__).with_name("crafter_knowledge_formal_scenes_v1.py"),
        ROOT / "experiments/crafter_knowledge_controlled_probe_v2.py",
        ROOT / "experiments/crafter_knowledge_protocol_v1.py",
        ROOT / "experiments/crafter_knowledge_authority_v6.py",
        ROOT / "experiments/crafter_knowledge_variance_v7.py",
        ROOT / "src/environments/crafter_public_grounding_v2.py",
        *sorted((ROOT / "src/knowledge").glob("*.py")),
    ]
    package = find_spec("crafter")
    if package is None or version("crafter") != "1.8.3":
        raise RuntimeError("需要绑定 Crafter 1.8.3")
    installed = Path(package.origin).parent
    files.extend([*sorted(installed.glob("*.py")), *sorted(installed.glob("*.yaml")),
                  *sorted((installed / "assets").glob("*.png"))])
    return {str(p.resolve()): file_sha256(p) for p in files}


def build_manifest(run_id, partition, scenes, queries, *, backend="native", sources=None):
    if partition not in PARTITIONS:
        raise PermissionError("封存下游不能成为取证来源")
    if backend == "native" and sources is None:
        sources = native_source_hashes()
    identifier(run_id, "run_id")
    if len(run_id) > 80:
        raise ValueError("run_id 过长")
    return dict(schema_version=VERSION, run_id=run_id, partition=partition, scope=scope(backend),
                source_sha256=deepcopy(sources if sources is not None else {}), scenes=deepcopy(scenes),
                queries=deepcopy(queries))


def validate_role_permit(partition, backend, manifest_sha256, permit, expected_permit_sha256):
    if partition not in PARTITIONS:
        raise PermissionError("封存下游不能进入取证")
    if partition == "development" or backend == "synthetic":
        if permit is not None or expected_permit_sha256 is not None:
            raise PermissionError("开发与合成来源不可使用正式执行授权")
        return
    expected = dict(partition=partition, manifest_sha256=manifest_sha256,
                    formal_scientific_freeze=True, execution_allowed=True, final_downstream_payload_access=False)
    if (type(permit) is not dict or canonical(permit) != canonical(expected) or type(expected_permit_sha256) is not str
            or fingerprint(permit) != expected_permit_sha256):
        raise PermissionError("真实 initialization/confirmation 需要独立冻结授权及绑定 SHA")


class PartitionLedger(ExecutionLedger):
    def __init__(self, limits, partition, *, output=None, frames=None, wall_seconds=300):
        if partition not in PARTITIONS or set(limits) != KINDS:
            raise ValueError("完整物理预算与开放分区必需")
        super().__init__(limits, output, frames)
        self.partition = partition
        self.started = time.perf_counter()
        self.wall_seconds = wall_seconds

    def reserve(self, **amounts):
        if time.perf_counter() - self.started >= self.wall_seconds:
            raise RuntimeError("物理执行壁钟预算已满")
        if any(self.counts.get(k, 0) + v > self.limits[k] for k, v in amounts.items()):
            raise RuntimeError("物理操作预算不足，探针整对尚未执行")

    def begin(self, kind, scene_id, **metadata):
        self.reserve(**{kind: 1})
        return super().begin(kind, scene_id, role=self.partition, **metadata)


class _CommitInventory(dict):
    """只观察第一次目标写入的前一刻，不改变目标写入值。"""
    def __init__(self, stock, target, before_commit):
        super().__init__(stock)
        self.target = target
        self.before_commit = before_commit

    def __setitem__(self, key, amount):
        if key == self.target and self[key] == 0 and amount > 0:
            self.before_commit()
        super().__setitem__(key, amount)


class NativeCrafterRoom(ControlledWorld):
    def __init__(self, scene, ledger, grounder):
        validate_scene(scene)
        if ledger.partition != scene["partition"]:
            raise PermissionError("物理账本与场景角色不同")
        import crafter
        from crafter import objects

        self.scene = deepcopy(scene)
        self.ledger, self.grounder = ledger, grounder
        self.executor = PublicPrimitiveExecutor()
        sid = scene["scene_id"]
        row, started = ledger.begin("construct", sid), time.perf_counter()
        with native_world_reset_counter() as resets:
            self._native = crafter.Env(area=(9, 9), seed=scene["seed"], reward=False, length=32)
        if tuple(self._native.action_names) != ACTION_NAMES:
            raise ValueError("原生动作集合变更")
        ledger.finish(row, started, internal_world_resets=resets["calls"])
        row, started = ledger.begin("reset", sid), time.perf_counter()
        with native_world_reset_counter() as resets:
            self._native.reset()
        ledger.finish(row, started, internal_world_resets=resets["calls"])
        row, started = ledger.begin("controlled_rebuild", sid), time.perf_counter()
        world = self._native._world
        with native_world_reset_counter() as resets:
            world.reset(seed=scene["seed"])
        for x, column in enumerate(scene["room"]):
            for y, material in enumerate(column):
                world[x, y] = material
        player = objects.Player(world, (4, 4))
        player.facing = tuple(scene["facing"])
        player.inventory.update(scene["initial_inventory"])
        world.add(player)
        self._native._player = player
        self._native._last_health = player.health
        self._native._update_time()
        self._done = False
        self._near, self._far = scene["table_near"], scene["table_far"]
        self._public = self._live_packet()
        ledger.finish(row, started, internal_world_resets=resets["calls"],
                      actual_room_sha256=fingerprint(self._audit_signature()["materials"]))

    def _live_packet(self):
        rgb = self._native._obs()
        packet = public_packet(rgb, {"inventory": self._native._player.inventory.copy()})
        packet["nearby"] = {"table": self.grounder.observe(rgb)["table_nearby"]}
        return packet

    def refresh(self):
        self._public = self._live_packet()

    def clone(self):
        row, started = self.ledger.begin("clone", self.scene["scene_id"]), time.perf_counter()
        result = object.__new__(NativeCrafterRoom)
        result.__dict__ = dict(self.__dict__, _native=deepcopy(self._native), _public=deepcopy(self._public))
        self.ledger.finish(row, started)
        return result

    def apply(self, intervention):
        if intervention["kind"] == "inventory":
            self._native._player.inventory[intervention["item"]] = intervention["value"]
        else:
            self._native._world[tuple(self._near)] = "stone"
            self._native._world[tuple(self._far)] = "table"

    def craft(self, target, before_commit):
        player = self._native._player
        stock = _CommitInventory(player.inventory, target, before_commit)
        player.inventory = stock
        try:
            return self.executor.execute(self, "make_" + target)
        finally:
            player.inventory = dict(stock)


def _capture_phase(world, label):
    world.refresh()
    packet = world.observation()
    phase = dict(facts=public_facts(packet), signature_sha256=canonical_hash(world._audit_signature()))
    if world.ledger.frames is not None:
        import numpy as np
        from os import fsync
        row = world.ledger.rows[-1]
        filename = f"{row['attempt_id']}-{label}.npy"
        path = Path(world.ledger.frames) / filename
        with path.open("xb") as handle:
            np.save(handle, packet["rgb"], allow_pickle=False)
            handle.flush()
            fsync(handle.fileno())
        phase.update(rgb_file=filename, rgb_sha256=file_sha256(path))
    return phase


def _craft_branch(world, target, predicate, *, late):
    launch = public_facts(world.observation())
    commit = []

    def before_commit():
        phase = _capture_phase(world, "pre-edit")
        original = world._audit_signature()
        assignment = _predicate_value(phase["facts"], predicate)
        intervention = _intervention(predicate)
        if late and assignment is True:
            world.apply(intervention)
            comparison = compare_intervention(original, world._audit_signature(), intervention)
            released = _capture_phase(world, "pre-commit")
        else:
            comparison = None
            released = phase
        commit.append(dict(original=phase, released=released, comparison=comparison))

    finish = public_facts(world.craft(target, before_commit))
    return dict(launch=launch, commit=commit, finish=finish)


def _enumerate_early(world, target, predicate):
    action = "make_" + target
    order = (action, *(a for a in ACTION_NAMES if a != action))
    launch = public_facts(world.observation())
    base_sha = canonical_hash(world._audit_signature())
    rows = []
    for command in order:
        child = world.clone()
        try:
            if canonical_hash(child._audit_signature()) != base_sha:
                raise ValueError("枚举前副本状态不一致")
            finish = public_facts(child.executor.execute(child, command))
            rows.append(dict(action=command, finish=finish))
            if _predicate_value(finish, predicate) is not False or finish["inventory"].get(target, 0) > 0:
                break
        finally:
            child.close()
    return dict(launch=launch, rows=rows)


def _run_physical(scene, predicate, ledger, factory):
    target = scene["target_item"]
    world = factory(scene, ledger)
    try:
        world.executor.execute(world, "noop")
        base = world._audit_signature()
        branches = []
        try:
            for _ in range(3):
                branch = world.clone()
                branches.append(branch)
                if canonical_hash(branch._audit_signature()) != canonical_hash(base):
                    raise ValueError("阶段对照使用了不同初始状态")
            control, early, late = branches
            control_result = _craft_branch(control, target, predicate, late=False)
            intervention = _intervention(predicate)
            early.apply(intervention)
            check = compare_intervention(base, early._audit_signature(), intervention)
            early_launch = _capture_phase(early, "early-launch")
            early_result = _enumerate_early(early, target, predicate)
            early_result["launch_phase"] = early_launch
            late_result = _craft_branch(late, target, predicate, late=True)
            return dict(control=control_result, early=early_result, late=late_result, early_comparison=check)
        finally:
            for branch in branches:
                branch.close()
    finally:
        world.close()


def _goal(facts, target):
    value = facts["inventory"].get(target)
    return value > 0 if type(value) is int else None


def _legal(comparison):
    return (comparison is not None and comparison["legal_and_comparable"] is True
            and bool(comparison["checks"]) and all(v is True for v in comparison["checks"].values()))


def adjudicate(trace, rows, target, predicate, parents):
    """只认有配对成本/公开转移支持的结果，分别裁决必要性和时间角色。"""
    pending = dict(outcome="UNKNOWN", start_role="bottom", reason="missing_or_noncomparable_proof")
    if trace is None or not rows or any(r["completed"] is not True for r in rows):
        return pending
    control, early, late = (trace[key] for key in ("control", "early", "late"))
    action = "make_" + target
    observed = [r["action"] for r in early["rows"]]
    ordered = [action, *[a for a in ACTION_NAMES if a != action]]
    steps = [r for r in rows if r["kind"] == "env_step"]
    if (not observed or observed != ordered[:len(observed)] or [r["action"] for r in steps] != ["noop", action, *observed, action]
            or sum(r["kind"] == "clone" for r in rows) != 3 + len(observed)
            or any(sum(r["kind"] == kind for r in rows) != 1 for kind in ("construct", "reset", "controlled_rebuild", "probe"))
            or any(r.get("native_step_delta") != 1 or r.get("world_tick_delta") != 1 for r in steps)):
        return pending
    if (not _legal(trace["early_comparison"])
            or early["launch_phase"]["facts"] != early["launch"]
            or early["launch_phase"]["signature_sha256"] != trace["early_comparison"]["after_fingerprint"]
            or any(_goal(branch["launch"], target) is not False for branch in (control, early, late))
            or _goal(control["finish"], target) is not True or control["launch"] != late["launch"]
            or any(_predicate_value(control["launch"], p) is not True for p in parents)
            or any(_predicate_value(early["launch"], p) is not True for p in parents if p != predicate)
            or _predicate_value(early["launch"], predicate) is not False
            or any(_predicate_value(row["finish"], predicate) is not False for row in early["rows"])):
        return pending
    results = [_goal(row["finish"], target) for row in early["rows"]]
    if any(value is None for value in results):
        return pending
    if results[-1] is True and not any(results[:-1]):
        outcome = "FOUND"
    elif len(results) == len(ACTION_NAMES) and not any(results):
        outcome = "PROVEN_UNREACHABLE"
    else:
        return pending
    answer = dict(outcome=outcome, start_role="bottom", reason="pre_commit_contrast_incomplete")
    if len(control["commit"]) != 1 or len(late["commit"]) != 1:
        return answer
    control_cut, late_cut = control["commit"][0], late["commit"][0]
    phases = (control_cut["original"], late_cut["original"], late_cut["released"])
    if (any(_goal(phase["facts"], target) is not False for phase in phases)
            or phases[0]["signature_sha256"] != phases[1]["signature_sha256"]
            or phases[0]["facts"] != phases[1]["facts"]
            or _predicate_value(phases[2]["facts"], predicate) is not False
            or _goal(late["finish"], target) is not True
            or _predicate_value(late["finish"], predicate) is not False):
        return answer
    prior = _predicate_value(phases[1]["facts"], predicate)
    if prior is None or (prior is True and not _legal(late_cut["comparison"])):
        return answer
    if prior is False and (phases[1] != phases[2] or late_cut["comparison"] is not None):
        return answer
    if outcome == "PROVEN_UNREACHABLE":
        return dict(outcome=outcome, start_role=1, reason="absent_before_launch_blocks_present_at_launch_releases_before_commit")
    if results[0] is True:
        return dict(outcome=outcome, start_role=0, reason="same_craft_launches_without_declared_threshold")
    return answer


def _facts_dto(facts):
    return dict(inventory={item: facts["inventory"].get(item) for item in COUNT_ITEMS},
                nearby={"table": facts["nearby"].get("table") if type(facts["nearby"].get("table")) is bool else None})


class FormalProducerV1:
    def __init__(self, manifest, *, expected_manifest_sha256, ledger=None, grounder=None, synthetic_factory=None,
                 permit=None, expected_permit_sha256=None):
        partition, backend = manifest.get("partition"), manifest.get("scope", {}).get("backend")
        validate_role_permit(partition, backend, expected_manifest_sha256, permit, expected_permit_sha256)
        digest(expected_manifest_sha256, "事前清单 SHA")
        if (set(manifest) != {"schema_version", "run_id", "partition", "scope", "source_sha256", "scenes", "queries"}
                or fingerprint(manifest) != expected_manifest_sha256 or manifest["schema_version"] != VERSION
                or canonical(manifest["scope"]) != canonical(scope(backend))):
            raise PermissionError("实际清单与冻结 SHA/范围不同")
        if backend == "native":
            if synthetic_factory is not None or manifest["source_sha256"] != native_source_hashes():
                raise PermissionError("原生签发必须使用版本化生产者与真实源码绑定")
            if ledger is not None and (grounder is None or ledger.output is None or ledger.frames is None
                    or any(not Path(p).resolve().is_relative_to(ROOT / "results") for p in (ledger.output, ledger.frames))):
                raise ValueError("真实取证需要公开识别器及项目内持久账本/帧目录")
        elif ledger is not None and synthetic_factory is None:
            raise ValueError("合成来源需要显式测试工厂")
        if ledger is not None and (ledger.partition != partition or ledger.rows):
            raise ValueError("取证需要同一分区空账本")
        self.scenes = {}
        for scene in manifest["scenes"]:
            validate_scene(scene)
            if (scene["partition"] != partition or scene["purpose"] != "atomic_probe"
                    or scene["scene_id"] in self.scenes):
                raise PermissionError("场景角色、用途或身份不匹配")
            self.scenes[scene["scene_id"]] = deepcopy(scene)
        for key in ("base_world_id", "seed"):
            if len({s[key] for s in self.scenes.values()}) != len(self.scenes):
                raise ValueError("独立基础场景身份重复")
        self.queries = set()
        for query in manifest["queries"]:
            if set(query) != {"scene_id", "predicate"} or query["scene_id"] not in self.scenes:
                raise ValueError("未冻结的探针请求")
            _intervention(query["predicate"])
            self.queries.add(fingerprint(query))
        if len(self.queries) != len(manifest["queries"]):
            raise ValueError("探针清单重复")
        self.manifest = deepcopy(manifest)
        self.ledger = ledger
        self.factory = synthetic_factory if backend == "synthetic" else lambda scene, book: NativeCrafterRoom(scene, book, grounder)
        self.entries, self.payloads, self.role_proofs = {}, {}, {}
        self.source = EvidenceSourceV2("crafter-v1:" + manifest["run_id"], VERSION,
            "acquisition" if partition == "initialization" else partition, partition != "development",
            scope(backend), expected_manifest_sha256, fingerprint(manifest["source_sha256"]))
        self.authority = EvidenceAuthorityV2(self.source, PublicEvidenceSchemaV2(SCHEMA), self._evidence,
            attempt_resolver=self._attempt, claim_verifier=self._verify_claim)

    def _evidence(self, key):
        return deepcopy(self.payloads[key])

    def _attempt(self, key):
        return deepcopy(self.entries[key]["receipt"])

    def _verify_claim(self, payload, claim):
        if claim["kind"] != "start_role":
            return "bottom"
        meta = payload["intervention_metadata"]
        proof = self.role_proofs.get(meta["evidence_id"])
        if proof is None or canonical(self.payloads[meta["evidence_id"]]) != canonical(payload):
            return "bottom"
        verdict = self._adjudicate(self.entries[meta["attempt_id"]], proof["parents"])
        return verdict["start_role"]

    def _adjudicate(self, entry, parents):
        scene = self.scenes[entry["query"]["scene_id"]]
        return adjudicate(entry["trace"], entry["rows"], scene["target_item"], entry["query"]["predicate"], parents)

    def _receipt(self, query, rows):
        scene = self.scenes[query["scene_id"]]
        if (not rows or rows[0]["kind"] != "probe" or rows[0]["predicate"] != query["predicate"]
                or any(r["role"] != self.manifest["partition"] or r["scene_id"] != scene["scene_id"] for r in rows)):
            raise ValueError("物理成本缺少同一探针的独立回执")
        return dict(producer=self.source.producer, source_version=VERSION,
                    attempt_id=self.manifest["run_id"] + ":" + rows[0]["attempt_id"], pair_id=fingerprint(query),
                    base_world_id=scene["base_world_id"], role=self.source.role, scope=self.source.scope,
                    executed=True, cost=sum(r["kind"] == "env_step" for r in rows))

    def collect(self, engine, query, mechanism):
        if self.ledger is None:
            raise PermissionError("只读恢复来源不能执行环境")
        if fingerprint(query) not in self.queries:
            raise PermissionError("探针不在已绑定清单")
        statement = _statement(mechanism)
        if (query["predicate"] not in statement["p_start"] or statement["scope"] != self.source.scope
                or mechanism.target["item"] != self.scenes[query["scene_id"]]["target_item"]
                or any(engine.claims.get(key) != claim for key, claim in specs(mechanism))):
            raise ValueError("请求与已注册的精确目标、条件或范围不同")
        if not engine.can_admit_probe(MAX_STEPS):
            return dict(status="not_executed", reason="budget_insufficient", actual_steps=0)
        verify_sources(self.manifest["source_sha256"])
        ledger, scene = self.ledger, self.scenes[query["scene_id"]]
        ledger.reserve(env_step=MAX_STEPS, clone=MAX_CLONES, construct=1, reset=1, controlled_rebuild=1, probe=1)
        start = len(ledger.rows)
        row, started = ledger.begin("probe", scene["scene_id"], predicate=query["predicate"]), time.perf_counter()
        trace, failure = None, None
        try:
            trace = _run_physical(scene, query["predicate"], ledger, self.factory)
            ledger.finish(row, started)
        except Exception as exc:
            failure = type(exc).__name__
        physical = deepcopy(ledger.rows[start:])
        receipt = self._receipt(query, physical)
        key = receipt["attempt_id"]
        self.entries[key] = dict(query=deepcopy(query), rows=physical, trace=trace, receipt=receipt, failure=failure)
        engine.record_attempt(self.authority.certify_attempt(receipt))
        if failure is not None:
            return dict(status="pending", attempt_id=key, reason="physical_execution_failed", actual_steps=receipt["cost"])
        return self.associate(engine, key, mechanism)

    def associate(self, engine, key, mechanism):
        entry = self.entries[key]
        predicate = entry["query"]["predicate"]
        statement = _statement(mechanism)
        if (self.scenes[entry["query"]["scene_id"]]["target_item"] != mechanism.target["item"]
                or statement["scope"] != self.source.scope or predicate not in statement["p_start"]
                or any(engine.claims.get(k) != claim for k, claim in specs(mechanism))):
            raise ValueError("证据只能关联已注册的精确命题与条件")
        verdict = self._adjudicate(entry, statement["p_start"])
        updates = []
        for kind, payload in self._prepare_evidence(key, mechanism, verdict):
            token = self.authority.certify(payload)
            subject = predicate_subject(predicate)
            for claim_id, claim in specs(mechanism):
                structural = kind == STRUCTURAL and (claim["kind"] == REACH or
                    claim["kind"] == "necessity" and claim["subject"] == subject)
                temporal = kind == TEMPORAL and claim["kind"] == "start_role" and claim["subject"] == subject
                if structural or temporal:
                    observation = self.authority.observation(token, claim)
                    update = engine.record(claim_id, observation, token)
                    updates.append(dict(claim_id=claim_id, observation=observation,
                                        counted=update.get("counted", False)))
        return dict(status="pending" if verdict["start_role"] == "bottom" or self.source.role == "development" else "verified",
                    attempt_id=key, reason=verdict["reason"], physical_verdict=verdict,
                    actual_steps=entry["receipt"]["cost"], updates=updates)

    def _prepare_evidence(self, key, mechanism, verdict):
        if verdict["outcome"] == "UNKNOWN":
            return
        entry = self.entries[key]
        receipt, trace = entry["receipt"], entry["trace"]
        predicate = entry["query"]["predicate"]
        context = _statement(mechanism)
        target = mechanism.target["item"]
        proof_kinds = [STRUCTURAL]
        if verdict["start_role"] != "bottom":
            proof_kinds.append(TEMPORAL)
        for kind in proof_kinds:
            temporal = kind == TEMPORAL
            evidence_id = fingerprint([key, context, kind])
            proof = "temporal_contrast" if temporal else "witness" if verdict["outcome"] == "FOUND" else "exhaustive_finite"
            after = trace["early"]["rows"][-1]["finish"]
            payload = dict(before_state=_facts_dto(trace["early"]["launch"]), after_state=_facts_dto(after),
                public_observation=dict(control=_facts_dto(trace["control"]["finish"]),
                    comparison_sha256=fingerprint(trace), physical_sha256=fingerprint(entry["rows"])),
                environment_scope=self.source.scope, evidence_validity="valid",
                intervention_metadata=dict(schema_version=EVIDENCE_VERSION, evidence_id=evidence_id,
                    **{k: v for k, v in receipt.items() if k != "scope"},
                    admissible_for_confirmation=self.source.admissible_for_confirmation,
                    outcome=verdict["outcome"], control_outcome="FOUND", window_steps=1,
                    target_id="capability:" + fingerprint(inventory(target)), mechanism_context_sha256=fingerprint(context),
                    intervention=dict(kind="ablation", subject=predicate_subject(predicate), assignment=0, temporal_role="whole_window"),
                    guarantee=dict(kind=proof, window_steps=1,
                        receipt_sha256=fingerprint(trace if temporal else trace["early"]),
                        control_receipt_sha256=fingerprint(trace["control"]))))
            if evidence_id in self.payloads and canonical(self.payloads[evidence_id]) != canonical(payload):
                raise ValueError("稳定证据身份发生冲突")
            self.payloads[evidence_id] = payload
            if temporal:
                self.role_proofs[evidence_id] = dict(parents=deepcopy(context["p_start"]))
            yield kind, payload

    def archive(self):
        return dict(schema_version=VERSION, source_manifest_sha256=self.source.manifest_sha256,
                    entries=deepcopy(self.entries), payloads=deepcopy(self.payloads), role_proofs=deepcopy(self.role_proofs))

    def restore_archive(self, archive, statements, *, expected_archive_sha256):
        """恢复独立回执，按原命题和原始轨迹重新生成所有 v2 信封。"""
        if (self.entries or self.ledger is not None or fingerprint(archive) != expected_archive_sha256
                or archive.get("source_manifest_sha256") != self.source.manifest_sha256
                or archive.get("schema_version") != VERSION):
            raise PermissionError("只读回执来源或绑定不一致")
        for key, entry in archive["entries"].items():
            if (fingerprint(entry["query"]) not in self.queries or key != entry["receipt"]["attempt_id"]
                    or self._receipt(entry["query"], entry["rows"]) != entry["receipt"]):
                raise ValueError("回执与独立账本不一致")
            self.entries[key] = deepcopy(entry)
        contexts = {fingerprint(_statement(m)): m for m in statements}
        associations = {(
            p["intervention_metadata"]["attempt_id"], p["intervention_metadata"]["mechanism_context_sha256"]
        ) for p in archive["payloads"].values()}
        for key, context in sorted(associations):
            mechanism = contexts[context]
            verdict = self._adjudicate(self.entries[key], _statement(mechanism)["p_start"])
            for _, payload in self._prepare_evidence(key, mechanism, verdict):
                self.authority.certify(payload)
        if canonical(self.archive()) != canonical(archive):
            raise ValueError("历史证据与原物理日志/条件不一致")


def initialize_k0(producer, engine):
    """初始化只把真实取证流程通过全部 v2 门的条目编入共享 K0。"""
    if producer.manifest["partition"] != "initialization":
        raise PermissionError("共享 K0 只接受独立 initialization 分区")
    candidate = initial_candidate(producer.source.scope["backend"])
    needed = {fingerprint(query) for s in producer.scenes.values() for query in requests(s, candidate)}
    if (needed != producer.queries or len(producer.scenes) < 13
            or any(s["target_item"] != "stone_pickaxe" or s["initial_inventory"].get("wood") != 1
                   for s in producer.scenes.values())):
        raise ValueError("K0 冻结清单须覆盖至少十三个基础场景的全部条件")
    register(engine, candidate)
    results = [producer.collect(engine, query, candidate) for query in producer.manifest["queries"]]
    accepted = [m.id for m in current_confirmed(engine, {candidate.id: candidate})]
    return dict(accepted_ids=accepted, status="ready" if accepted else "pending",
                role="initialization", core_source_role=producer.source.role,
                backend=producer.source.scope["backend"], manifest_sha256=producer.source.manifest_sha256,
                snapshot_sha256=fingerprint(engine.to_dict()), attempts=results,
                injected_error_id=initial_error(producer.source.scope["backend"]).id)


def execute_initialization(manifest, *, expected_manifest_sha256, permit, expected_permit_sha256, output, budget):
    """供冻结后的真实初始化驱动调用。输入与待运行分区显式绑定。"""
    if manifest.get("partition") != "initialization" or manifest.get("scope") != scope("native"):
        raise PermissionError("真实 K0 入口仅接收独立原生初始化清单")
    validate_role_permit("initialization", "native", expected_manifest_sha256, permit, expected_permit_sha256)
    if fingerprint(manifest) != expected_manifest_sha256:
        raise PermissionError("初始化清单 SHA 不符")
    output = Path(output).resolve()
    if not output.is_relative_to(ROOT / "results"):
        raise PermissionError("初始化证据必须保存在项目 results")
    from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
    output.mkdir(exist_ok=False)
    frames = output / "frames"
    frames.mkdir()
    probe_count = len(manifest["queries"])
    limits = dict(construct=probe_count, reset=probe_count, controlled_rebuild=probe_count,
                  env_step=budget, clone=probe_count * MAX_CLONES, probe=probe_count)
    ledger = PartitionLedger(limits, "initialization", output=output / "execution-ledger.jsonl", frames=frames, wall_seconds=1200)
    producer = FormalProducerV1(manifest, expected_manifest_sha256=expected_manifest_sha256,
        ledger=ledger, grounder=CrafterPublicGrounder(assume_legal_player_cell=True),
        permit=permit, expected_permit_sha256=expected_permit_sha256)
    engine = KnowledgeEvolutionV2(statistics(budget), scope=scope("native"), authorities=[producer.authority])
    write_json(output / "manifest.json", manifest)
    try:
        result = initialize_k0(producer, engine)
        write_json(output / "result.json", result)
    finally:
        write_json(output / "receipts.json", producer.archive())
        write_json(output / "engine.json", engine.to_dict())
    return result
