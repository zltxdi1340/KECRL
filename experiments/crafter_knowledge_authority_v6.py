"""Crafter 受控生产者到共享 Knowledge v2 的开发专用信任适配。

这里只信任本模块直接调用的、源码已绑定的 controlled_probe_v2；没有
Agent 上传证书/成本并自我签发的入口。合成后端显式标记，不能产生正式证据。
该边界是研究进程内访问约定，不是针对恶意 Python 调用者的安全沙箱。
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import inspect
import json
from pathlib import Path

from experiments.crafter_knowledge_controlled_probe_v2 import (
    ACTION_NAMES, SCOPE, TARGETS, ControlledWorld, ExecutionLedger,
    PublicPrimitiveExecutor, run_probe, validate_certificate, validate_intervention,
    validate_scene,
)
from experiments.crafter_knowledge_protocol_v1 import PUBLIC_ITEMS
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import (
    VERSION as EVIDENCE_VERSION, EvidenceAuthorityV2, EvidenceSourceV2,
    PublicEvidenceSchemaV2, canonical, digest, fingerprint,
)
from src.knowledge.statistics_v2 import identifier


VERSION = "crafter_knowledge_authority_v6"
ROOT = Path(__file__).resolve().parents[1]
SOURCE_PATHS = (
    "experiments/crafter_knowledge_authority_v6.py",
    "experiments/crafter_knowledge_evolution_runner_v6.py",
    "experiments/crafter_knowledge_controlled_probe_v2.py",
    "experiments/crafter_knowledge_protocol_v1.py",
    "src/environments/crafter_public_grounding_v2.py",
    "src/knowledge/contracts.py", "src/knowledge/evolution.py",
    "src/knowledge/statistics_v2.py", "src/knowledge/evidence_v2.py",
    "src/knowledge/evolution_v2.py",
)
MAX_PROBE_STEPS = 3 + len(ACTION_NAMES)
LIMITS = {"construct", "reset", "controlled_rebuild", "probe", "env_step", "clone"}
FACT_LAYOUT = {"inventory": {k: "count" for k in sorted(PUBLIC_ITEMS)},
               "nearby": {"table": "flag"}}
LAYOUTS = {
    "before_state": FACT_LAYOUT, "after_state": FACT_LAYOUT,
    "public_observation": {
        "control_before": FACT_LAYOUT, "control_after": FACT_LAYOUT,
        "target_observed": "flag", "certificate_sha256": "sha256",
        "ledger_sha256": "sha256",
    },
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: file_sha256(ROOT / name) for name in SOURCE_PATHS}


def _backend_hash(factory):
    target = factory if inspect.isfunction(factory) or inspect.isclass(factory) else type(factory)
    path = inspect.getsourcefile(target)
    if path is None:
        raise ValueError("合成后端必须有可绑定的源码文件")
    return file_sha256(path)


def make_development_binding(run_id, scenes, probes, *, synthetic_factory=None):
    """执行前生成开发清单；其 SHA 应由可信驱动单独保管，不由 Agent 提供。"""
    value = dict(
        schema_version=VERSION, run_id=run_id, role="development",
        admissible_for_confirmation=False, formal_result=False,
        backend="synthetic" if synthetic_factory is not None else "native",
        backend_sha256=_backend_hash(synthetic_factory) if synthetic_factory is not None else None,
        scope=deepcopy(SCOPE), source_sha256=source_hashes(),
        scenes=deepcopy(scenes), probes=deepcopy(probes),
    )
    _validate_binding(value)
    return value


def _validate_binding(value):
    # 先审角色，后审场景/证据；封存分区不进入载荷处理。
    if type(value) is not dict or value.get("role") != "development":
        raise PermissionError("v6 只开放 development，confirmation/final_downstream 继续封存")
    fields = {"schema_version", "run_id", "role", "admissible_for_confirmation",
              "formal_result", "backend", "backend_sha256", "scope", "source_sha256",
              "scenes", "probes"}
    if set(value) != fields or value["schema_version"] != VERSION:
        raise ValueError("完整版本化 v6 绑定必需")
    identifier(value["run_id"], "run_id")
    if len(value["run_id"]) > 80:
        raise ValueError("run_id 过长")
    if (value["admissible_for_confirmation"] is not False or value["formal_result"] is not False
            or canonical(value["scope"]) != canonical(SCOPE)):
        raise PermissionError("开发权限/范围不允许提升")
    if value["backend"] not in {"native", "synthetic"}:
        raise ValueError("未知后端")
    if value["backend"] == "synthetic":
        digest(value["backend_sha256"], "合成后端 SHA")
    elif value["backend_sha256"] is not None:
        raise ValueError("原生后端不能使用合成源码绑定")
    if value["source_sha256"] != source_hashes():
        raise PermissionError("生产者/适配器/共享 v2 源码与执行绑定不符")
    if type(value["scenes"]) is not list or type(value["probes"]) is not list:
        raise ValueError("显式开发场景和探针清单必需")
    allowed = {"scene_id", "base_world_id", "world_id", "parent_layout_id", "seed",
               "role", "development_stage", "target_item", "context_index", "table_offset",
               "player_facing", "initial_inventory"}
    ids = set()
    for scene in value["scenes"]:
        if type(scene) is not dict or set(scene) - allowed:
            raise ValueError("场景出现未许可字段")
        validate_scene(scene)
        for key in ("scene_id", "base_world_id"):
            identifier(scene[key], key)
        if type(scene["seed"]) is not int or set(scene["initial_inventory"]) - PUBLIC_ITEMS:
            raise ValueError("严格种子与公开库存必需")
        if scene["scene_id"] in ids:
            raise ValueError("重复场景")
        ids.add(scene["scene_id"])
    seen = set()
    for probe in value["probes"]:
        if type(probe) is not dict or set(probe) != {"scene_id", "intervention"}:
            raise ValueError("显式场景/干预配对必需")
        if probe["scene_id"] not in ids:
            raise ValueError("探针不在开发场景清单")
        validate_intervention(probe["intervention"])
        key = fingerprint(probe)
        if key in seen:
            raise ValueError("重复查询请作为新的物理调用记录，不要复制清单")
        seen.add(key)
    canonical(value)


def _predicate(value):
    if type(value) is not dict:
        raise ValueError("冻结 Schema 要求原子谓词字典")
    if value.get("name") == "inventory_at_least":
        if (set(value) != {"name", "item", "threshold"} or value["item"] not in PUBLIC_ITEMS
                or type(value["threshold"]) is not int or not 1 <= value["threshold"] <= 9):
            raise ValueError("非法库存阈值谓词")
    elif value != {"name": "nearby", "object": "table"}:
        raise ValueError("冻结 Schema 只允许公开库存阈值及 table 邻近谓词")
    return deepcopy(value)


def mechanism_statement(mechanism):
    """语义身份包括全部父项、精确阈值、角色、目标、时间解释和范围。"""
    if not isinstance(mechanism, Mechanism):
        raise TypeError("复用原生 Mechanism 合约")
    identifier(mechanism.id, "mechanism id")
    if len(mechanism.id) > 100 or canonical(dict(mechanism.applicability_scope)) != canonical(SCOPE):
        raise ValueError("机制 id 或范围非法")
    start = [_predicate(dict(p)) for p in mechanism.p_start]
    hold = [_predicate(dict(p)) for p in mechanism.p_hold]
    if not start or len({canonical(p) for p in start}) != len(start):
        raise ValueError("非空且不重复的起始条件必需")
    if len({(p["name"], p.get("item", p.get("object"))) for p in start}) != len(start):
        raise ValueError("同一资源的多个阈值须先规范化为单个谓词")
    if len({canonical(p) for p in hold}) != len(hold):
        raise ValueError("重复保持条件")
    target = _predicate(dict(mechanism.target))
    if target.get("item") not in TARGETS or target.get("threshold") != 1:
        raise ValueError("目标超出三个受控 Capability")
    if mechanism.reference_time not in (None, {"window_steps": 1}):
        raise ValueError("尚不支持其他时间语义")
    return dict(p_start=sorted(start, key=canonical), p_hold=sorted(hold, key=canonical),
                target=target, scope=deepcopy(SCOPE), reference_time=deepcopy(mechanism.reference_time),
                time_interpretation="exact_initial_controlled_state_H1")


def mechanism_dto(mechanism):
    mechanism_statement(mechanism)
    return dict(id=mechanism.id, p_start=[dict(p) for p in mechanism.p_start],
                p_hold=[dict(p) for p in mechanism.p_hold], target=dict(mechanism.target),
                applicability_scope=dict(mechanism.applicability_scope),
                reference_time=deepcopy(mechanism.reference_time), cognitive_status=mechanism.cognitive_status)


def predicate_subject(predicate):
    return "predicate:" + fingerprint(_predicate(predicate))


def claim_specs(mechanism):
    statement = mechanism_statement(mechanism)
    common = dict(target_id="capability:" + fingerprint(statement["target"]),
                  mechanism_context_sha256=fingerprint(statement))
    result = [dict(id=mechanism.id + ":reachability", kind="reachability", subject=None, **common)]
    for role, parents in (("start", statement["p_start"]), ("hold", statement["p_hold"])):
        for parent in parents:
            subject = predicate_subject(parent)
            for kind in (("necessity", "start_role") if role == "start" else ("hold_role",)):
                result.append(dict(id=f"{mechanism.id}:{kind}:{subject[10:]}",
                                   kind=kind, subject=subject, **common))
    return result


def _facts(snapshot):
    if snapshot is None:
        return {"inventory": {k: None for k in sorted(PUBLIC_ITEMS)}, "nearby": {"table": None}}
    return {"inventory": {k: snapshot["inventory"].get(k) for k in sorted(PUBLIC_ITEMS)},
            "nearby": {"table": snapshot["nearby"]["table"] if type(snapshot["nearby"]["table"]) is bool else None}}


def _holds(parent, snapshot):
    if parent["name"] == "nearby":
        return snapshot["nearby"]["table"] is True
    value = snapshot["inventory"].get(parent["item"])
    return type(value) is int and value >= parent["threshold"]


class _FactRecordingExecutor(PublicPrimitiveExecutor):
    """同一原生动作执行器，只在可信侧旁录公开 facts，不改变动作或能力。"""
    def __init__(self):
        self.steps = []

    def execute(self, world, action_name):
        packet = super().execute(world, action_name)
        self.steps.append(dict(action=action_name, facts=deepcopy({
            "inventory": packet["inventory"], "nearby": packet["nearby"]})))
        return packet


class CrafterKnowledgeAuthorityV6:
    """可信驱动持有；不要把本对象/ledger/证书存储交给 learner。"""

    def __init__(self, binding, *, expected_manifest_sha256, ledger=None, synthetic_factory=None):
        _validate_binding(binding)
        digest(expected_manifest_sha256, "独立清单 SHA")
        if fingerprint(binding) != expected_manifest_sha256:
            raise PermissionError("清单不是可信驱动预先绑定的版本")
        if synthetic_factory is not None and (
                binding["backend"] != "synthetic" or _backend_hash(synthetic_factory) != binding["backend_sha256"]):
            raise PermissionError("测试后端与清单不符")
        if ledger is not None:
            self._validate_new_ledger(binding, ledger)
        self._binding = canonical(binding)
        self._ledger, self._factory = ledger, synthetic_factory
        self._entries, self._evidence, self._contexts = {}, {}, {}
        self.manifest_sha256 = expected_manifest_sha256
        source = EvidenceSourceV2(
            "crafter-v6:" + binding["run_id"], VERSION, "development", False,
            deepcopy(SCOPE), expected_manifest_sha256, fingerprint(binding["source_sha256"]))
        self.authority = EvidenceAuthorityV2(
            source, PublicEvidenceSchemaV2(LAYOUTS), self._resolve_evidence,
            attempt_resolver=self._resolve_attempt)

    @property
    def binding(self):
        return json.loads(self._binding)

    def _resolve_attempt(self, attempt_id):
        return deepcopy(self._entries[attempt_id]["receipt"])

    def _resolve_evidence(self, evidence_id):
        return deepcopy(self._evidence[evidence_id])

    def verified_attempt(self, attempt_id):
        return self.authority.certify_attempt(self._resolve_attempt(attempt_id))

    @staticmethod
    def _validate_new_ledger(binding, ledger):
        if not isinstance(ledger, ExecutionLedger) or set(ledger.limits) != LIMITS:
            raise ValueError("必须使用完整物理 ExecutionLedger")
        if ledger.rows or ledger.counts:
            raise ValueError("新执行器需要独立空账本；历史恢复使用冻结回执")
        if binding["backend"] == "native":
            if ledger.output is None or ledger.frames is None:
                raise ValueError("真实执行必须事先绑定持久账本和 RGB 帧目录")
            for path in (Path(ledger.output), Path(ledger.frames)):
                resolved = path.resolve()
                if not any(resolved.is_relative_to(ROOT / name) for name in ("results", "logs")):
                    raise ValueError("原生唯一证据必须保存在项目 results/logs")
            if not Path(ledger.output).parent.is_dir() or not Path(ledger.frames).is_dir():
                raise ValueError("先准备证据目录，再开放执行")

    def enable_continuation(self, ledger, *, synthetic_factory=None):
        """恢复完毕后显式接续空账本；旧物理行只恢复身份，不重新调用环境。"""
        binding = self.binding
        _validate_binding(binding)
        self._validate_new_ledger(binding, ledger)
        if binding["backend"] == "synthetic" and (
                synthetic_factory is None or _backend_hash(synthetic_factory) != binding["backend_sha256"]):
            raise PermissionError("续行合成后端必须与冻结清单一致")
        if binding["backend"] == "native" and synthetic_factory is not None:
            raise PermissionError("原生续行不能替换合成世界")
        rows = [deepcopy(row) for entry in self._entries.values() for row in entry["ledger_rows"]]
        rows.sort(key=lambda row: int(row["attempt_id"].removeprefix("attempt_")))
        if any(row["attempt_id"] != f"attempt_{i:06d}" for i, row in enumerate(rows)):
            raise ValueError("历史物理账本不连续或重复，不能安全续行")
        counts = dict(Counter(row["kind"] for row in rows))
        if any(counts.get(k, 0) > ledger.limits[k] for k in LIMITS):
            raise ValueError("新物理预算不能小于历史实际消耗")
        ledger._write(dict(event="v6_continuation", manifest_sha256=self.manifest_sha256,
                           receipt_archive_sha256=fingerprint(self.receipt_archive()), restored_counts=counts))
        ledger.rows, ledger.counts = rows, counts
        self._ledger, self._factory = ledger, synthetic_factory

    def _capture(self, scene, intervention, rows, public_steps, certificate, failure):
        if not rows or rows[0]["kind"] != "probe":
            raise ValueError("缺少真实探针起点；不得自报成本")
        seen = set()
        for row in rows:
            if (row["kind"] not in LIMITS or row["role"] != "development"
                    or row["scene_id"] != scene["scene_id"] or row["attempt_id"] in seen
                    or type(row["completed"]) is not bool):
                raise ValueError("物理账本身份/角色冲突")
            seen.add(row["attempt_id"])
        if rows[0]["intervention"] != intervention:
            raise ValueError("探针账本与请求干预不同")
        counts = dict(Counter(row["kind"] for row in rows))
        attempt_id = self.binding["run_id"] + ":" + rows[0]["attempt_id"]
        receipt = dict(
            producer=self.authority.source["producer"], source_version=VERSION,
            attempt_id=attempt_id, pair_id="pair:" + fingerprint(dict(scene=scene["scene_id"], intervention=intervention)),
            base_world_id=scene["base_world_id"], role="development", scope=deepcopy(SCOPE),
            executed=True, cost=counts.get("env_step", 0))
        # 非 JSON 的证据/旁录也不能使独立物理回执丢失；只保留失败类型。
        # 语义、合法性及证据认证仍在 runner.record_attempt 之后执行。
        try:
            canonical(certificate)
            canonical(public_steps)
        except ValueError:
            certificate, public_steps, failure = None, [], "EvidenceSerializationError"
        entry = dict(receipt=receipt, scene_id=scene["scene_id"], intervention=deepcopy(intervention),
                     counts=counts, ledger_rows=deepcopy(rows), ledger_sha256=fingerprint(rows),
                     public_steps=deepcopy(public_steps), certificate=deepcopy(certificate), failure=failure)
        canonical(entry)
        if attempt_id in self._entries:
            raise ValueError("物理 attempt_id 已存在")
        self._entries[attempt_id] = entry
        return attempt_id

    def execute_probe(self, scene_id, intervention):
        """仅可信 runner 调用；回执先于证据转换产生，包括异常执行消耗。"""
        binding = self.binding
        _validate_binding(binding)
        query = dict(scene_id=scene_id, intervention=intervention)
        if query not in binding["probes"]:
            raise PermissionError("查询不在事前开发清单")
        if self._ledger is None:
            raise PermissionError("恢复用只读 authority 不执行环境")
        scene = next(s for s in binding["scenes"] if s["scene_id"] == scene_id)
        if binding["backend"] == "synthetic":
            if self._factory is None:
                raise PermissionError("合成后端未绑定；不能回退到原生环境")
            factory, grounder = self._factory, object()
        else:
            from importlib.metadata import version
            from src.environments.crafter_public_grounding_v2 import CrafterPublicGrounder
            if version("crafter") != SCOPE["version"]:
                raise PermissionError("Crafter 安装版本不同")
            factory, grounder = ControlledWorld, CrafterPublicGrounder(assume_legal_player_cell=True)
        start = len(self._ledger.rows)
        certificate, failure = None, None
        executor = _FactRecordingExecutor()
        try:
            certificate = run_probe(scene, intervention, ledger=self._ledger, grounder=grounder,
                                    executor=executor, world_factory=factory)
        except Exception as exc:
            # 只对外披露异常类型，私有世界/异常正文不进入 learner 或核心状态。
            failure = type(exc).__name__
        return self._capture(scene, intervention, self._ledger.rows[start:], executor.steps, certificate, failure)

    def attempt_summary(self, attempt_id):
        entry = self._entries[attempt_id]
        return dict(attempt_id=attempt_id, counts=deepcopy(entry["counts"]), failure=entry["failure"])

    def _validate_proof_journal(self, entry, certificate):
        rows = entry["ledger_rows"]
        if not all(r["completed"] for r in rows):
            raise ValueError("未完成物理操作不能签发证据")
        steps = [r for r in rows if r["kind"] == "env_step"]
        actions = [r["action"] for r in steps]
        n = certificate["proof_summary"]["action_count"]
        if type(n) is not int or not 0 <= n <= len(ACTION_NAMES):
            raise ValueError("枚举动作数非法")
        order = ["make_" + certificate["target_item"],
                 *[a for a in ACTION_NAMES if a != "make_" + certificate["target_item"]]]
        if (actions != ["noop", "noop", "make_" + certificate["target_item"], *order[:n]]
                or entry["counts"].get("clone", 0) != n
                or any(entry["counts"].get(k, 0) != 2 for k in ("construct", "reset", "controlled_rebuild"))):
            raise ValueError("证书枚举与独立执行账本不符")
        if any(type(r.get("native_step_delta")) is not int or r["native_step_delta"] != 1
               or type(r.get("world_tick_delta")) is not int or r["world_tick_delta"] != 1 for r in steps):
            raise ValueError("一步窗口缺少真实子步保证")
        public_steps = entry["public_steps"]
        if [row["action"] for row in public_steps] != actions:
            raise ValueError("公开事实旁录与真实执行动作不一致")
        for index, key in enumerate(("public_before_control", "public_before_ablated", "public_after_control")):
            if public_steps[index]["facts"] != certificate[key]:
                raise ValueError("证书公开事实与执行旁录不一致")
        if n and public_steps[-1]["facts"] != certificate["public_after_ablated"]:
            raise ValueError("证书结论后态与执行旁录不一致")
        if certificate["outcome"] == "FOUND" and n < 1:
            raise ValueError("FOUND 缺少已执行见证")
        if certificate["outcome"] != "UNKNOWN" and not all(certificate["legality_audit"]["checks"].values()):
            raise ValueError("合法性汇总与逐项审计冲突")

    def verified_evidence(self, attempt_id, mechanism):
        entry = self._entries[attempt_id]
        if entry["failure"] is not None or entry["certificate"] is None:
            return None, ("evidence_conversion_or_certification_rejected" if entry["failure"] == "EvidenceSerializationError"
                          else "probe_execution_failed")
        certificate = entry["certificate"]
        validate_certificate(certificate)
        self._validate_proof_journal(entry, certificate)
        scene = next(s for s in self.binding["scenes"] if s["scene_id"] == entry["scene_id"])
        if any(certificate[k] != scene[k] for k in ("scene_id", "base_world_id", "target_item")) or certificate["intervention"] != entry["intervention"]:
            raise ValueError("证书场景/干预身份与物理回执不同")
        statement = mechanism_statement(mechanism)
        if certificate["target_item"] != statement["target"]["item"]:
            return None, "different_target"
        parents = statement["p_start"]
        if not all(_holds(p, certificate["public_before_control"]) for p in parents):
            return None, "control_preconditions_not_met"
        intervention = certificate["intervention"]
        ablated = [p for p in parents if (
            intervention["kind"] == "inventory" and p.get("item") == intervention["item"]
            or intervention["kind"] == "table_nearby" and p["name"] == "nearby")
            and not _holds(p, certificate["public_before_ablated"])]
        if len(ablated) != 1:
            return None, "intervention_does_not_negate_exact_predicate"
        if any(_holds(ablated[0], row["facts"]) for row in [entry["public_steps"][1], *entry["public_steps"][3:]]):
            return None, "whole_window_assignment_not_held"
        if any(not _holds(p, certificate["public_before_ablated"]) for p in parents if p != ablated[0]):
            return None, "other_preconditions_not_held"
        # p_hold/时序对照尚未生产：不将整窗消融伪装成 temporal_contrast。
        if statement["p_hold"]:
            return None, "hold_role_verifier_missing"
        outcome = certificate["outcome"]
        proof = "exhaustive_finite" if outcome == "PROVEN_UNREACHABLE" else "witness" if outcome == "FOUND" else "none"
        header = entry["receipt"]
        spec = claim_specs(mechanism)[0]
        evidence_id = "evidence:" + fingerprint(dict(attempt_id=attempt_id, context=statement))
        payload = dict(
            before_state=_facts(certificate["public_before_ablated"]),
            after_state=_facts(certificate["public_after_ablated"]),
            public_observation=dict(
                control_before=_facts(certificate["public_before_control"]),
                control_after=_facts(certificate["public_after_control"]),
                target_observed=None if outcome == "UNKNOWN" else outcome == "FOUND",
                certificate_sha256=certificate["certificate_sha256"], ledger_sha256=entry["ledger_sha256"]),
            environment_scope=deepcopy(SCOPE), evidence_validity=certificate["validity"],
            intervention_metadata=dict(
                schema_version=EVIDENCE_VERSION, **{k: header[k] for k in (
                    "producer", "source_version", "attempt_id", "pair_id", "base_world_id", "role", "executed", "cost")},
                admissible_for_confirmation=False, evidence_id=evidence_id, outcome=outcome,
                control_outcome="FOUND" if certificate["control_found"] else "UNKNOWN", window_steps=1,
                target_id=spec["target_id"], mechanism_context_sha256=spec["mechanism_context_sha256"],
                intervention=dict(kind="ablation", subject=predicate_subject(ablated[0]),
                                  assignment=0, temporal_role="whole_window"),
                guarantee=dict(kind=proof, window_steps=1,
                               receipt_sha256=fingerprint(dict(ledger_sha256=entry["ledger_sha256"],
                                                               public_steps=entry["public_steps"])) if proof != "none" else None,
                               control_receipt_sha256=certificate["certificate_sha256"] if certificate["control_found"] else None)))
        if evidence_id in self._evidence and canonical(self._evidence[evidence_id]) != canonical(payload):
            raise ValueError("稳定证据身份冲突")
        self._evidence[evidence_id] = deepcopy(payload)
        self._contexts[evidence_id] = dict(attempt_id=attempt_id, mechanism=mechanism_dto(mechanism))
        return self.authority.certify(payload), "development_not_admissible"

    def receipt_archive(self):
        """可信侧持久化；不能作为 Agent 观测。SHA 必须在恢复文件之外绑定。"""
        return dict(schema_version=VERSION, manifest_sha256=self.manifest_sha256,
                    entries=deepcopy(self._entries), contexts=deepcopy(self._contexts),
                    evidence=deepcopy(self._evidence))

    def save_receipt_archive(self, path):
        """不可覆盖的独立回执文件；返回供可信驱动另存的完整性 SHA。"""
        import os
        payload = canonical(self.receipt_archive()).encode()
        with Path(path).open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def from_receipt_archive(cls, binding, archive, *, expected_manifest_sha256, expected_archive_sha256):
        obj = cls(binding, expected_manifest_sha256=expected_manifest_sha256)
        digest(expected_archive_sha256, "独立回执归档 SHA")
        if fingerprint(archive) != expected_archive_sha256:
            raise PermissionError("回执归档与可信驱动绑定不符")
        if (set(archive) != {"schema_version", "manifest_sha256", "entries", "contexts", "evidence"}
                or archive["schema_version"] != VERSION or archive["manifest_sha256"] != obj.manifest_sha256):
            raise ValueError("完整 v6 可信回执归档必需")
        scenes = {s["scene_id"]: s for s in binding["scenes"]}
        for attempt_id, entry in archive["entries"].items():
            if dict(scene_id=entry["scene_id"], intervention=entry["intervention"]) not in binding["probes"]:
                raise PermissionError("归档查询不在开发清单")
            restored = obj._capture(scenes[entry["scene_id"]], entry["intervention"],
                                    entry["ledger_rows"], entry["public_steps"], entry["certificate"], entry["failure"])
            if restored != attempt_id or canonical(obj._entries[attempt_id]) != canonical(entry):
                raise ValueError("归档物理成本/身份与账本不一致")
        for context in archive["contexts"].values():
            obj.verified_evidence(context["attempt_id"], Mechanism(**context["mechanism"]))
        if canonical(obj.receipt_archive()) != canonical(archive):
            raise ValueError("归档证据与受控生产回执不一致")
        return obj
