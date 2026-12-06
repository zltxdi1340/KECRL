"""Crafter 开发受控探针 → 原生 KnowledgeEvolutionV2；零训练、无评分器。

先写物理 attempt 成本，后转换/认证证据。恢复重新绑定独立回执，直接调用
原生 to_dict/from_dict，不导入 v4/v5 shadow confirmed/K0 计数。
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

from experiments.crafter_knowledge_authority_v6 import (
    MAX_PROBE_STEPS, CrafterKnowledgeAuthorityV6, claim_specs, mechanism_dto,
)
from src.knowledge.contracts import Mechanism
from src.knowledge.evidence_v2 import canonical, digest, public_tree
from src.knowledge.evolution_v2 import KnowledgeEvolutionV2, ExecutedProbeBudgetViolation
from src.knowledge.statistics_v2 import count


VERSION = "crafter_knowledge_evolution_runner_v6"


class CrafterKnowledgeEvolutionRunnerV6:
    def __init__(self, authority, config):
        if not isinstance(authority, CrafterKnowledgeAuthorityV6):
            raise TypeError("Crafter v6 可信受控生产者必需")
        if config.get("budget_unit") != "env_step":
            raise ValueError("v6 主预算单位固定为上层 env.step；reset/clone 另列账本")
        count(config.get("budget"), "上层 env.step 硬预算")
        self.producer = authority
        self.evolution = KnowledgeEvolutionV2(
            config, scope=authority.authority.source["scope"], authorities=[authority.authority])
        # 这里只存原生 Mechanism 的声明；状态、统计和谱系均在共享 v2 内。
        self.mechanisms = {}
        self.events = []

    def register_mechanism(self, mechanism, *, derived_from=None):
        dto = mechanism_dto(mechanism)
        specs = claim_specs(mechanism)
        # cognitive_status 是输入标签，不允许向 v2 导入 confirmed 或支持数。
        if mechanism.id in self.mechanisms or derived_from is not None and derived_from not in self.mechanisms:
            raise ValueError("重复机制或缺失派生父项")
        for spec in specs:
            self.evolution.register_claim(spec["id"], **{k: v for k, v in spec.items() if k != "id"})
        self.evolution.register_mechanism(mechanism.id, [s["id"] for s in specs], derived_from=derived_from)
        self.mechanisms[mechanism.id] = dto
        return self.evolution.assess_mechanism(mechanism.id)

    def _event(self, attempt_id, status, reason, *, charged_cost=0, updates=None):
        # 原生重复回执返回 0.0；物理 env.step 日志仍使用严格整数单位。
        if type(charged_cost) is float and charged_cost == 0.:
            charged_cost = 0
        count(charged_cost, "事件物理成本")
        result = dict(attempt_id=attempt_id, status=status, reason=reason,
                      charged_cost=charged_cost, updates=updates or [],
                      budget_remaining=self.evolution.budget_remaining)
        self.events.append(deepcopy(result))
        return result

    def run_probe(self, scene_id, intervention, *, mechanism_ids=None):
        if any(event["status"] == "stopped" for event in self.events):
            raise RuntimeError("先前已执行超预算；本次运行停止，不得继续环境调用")
        ids = list(self.mechanisms) if mechanism_ids is None else list(mechanism_ids)
        if len(set(ids)) != len(ids) or any(key not in self.mechanisms for key in ids):
            raise ValueError("探针引用未注册或重复机制")
        if not self.evolution.can_admit_probe(MAX_PROBE_STEPS):
            return self._event(None, "not_executed", "budget_insufficient_for_worst_case")
        attempt_id = self.producer.execute_probe(scene_id, intervention)
        return self.consume_attempt(attempt_id, mechanism_ids=ids)

    def consume_attempt(self, attempt_id, *, mechanism_ids=None):
        """可恢复已执行回执；即使后续证据转换失败，成本仍已入原生状态。"""
        receipt = self.producer.verified_attempt(attempt_id)
        try:
            cost = self.evolution.record_attempt(receipt)
        except ExecutedProbeBudgetViolation:
            self._event(attempt_id, "stopped", "executed_probe_budget_violation")
            raise  # 真实消耗仍完整保留在独立物理归档；禁止静默丢弃/修改预算。
        ids = list(self.mechanisms) if mechanism_ids is None else list(mechanism_ids)
        if len(set(ids)) != len(ids) or any(key not in self.mechanisms for key in ids):
            return self._event(attempt_id, "pending", "invalid_mechanism_selection",
                               charged_cost=cost["charged_cost"])
        updates, reasons = [], []
        for key in ids:
            mechanism = Mechanism(**self.mechanisms[key])
            try:
                evidence, reason = self.producer.verified_evidence(attempt_id, mechanism)
                if evidence is None:
                    reasons.append(reason)
                    continue
                for spec in claim_specs(mechanism):
                    value = self.producer.authority.observation(evidence, self.evolution.claims[spec["id"]])
                    result = self.evolution.record(spec["id"], value, evidence)
                    updates.append(dict(claim_id=spec["id"], observation=value,
                                        pending_reason="temporal_contrast_not_available" if spec["kind"] in {"start_role", "hold_role"} else reason,
                                        counted=result.get("counted", False),
                                        duplicate=result.get("duplicate", False)))
                reasons.append(reason)
            except (ValueError, PermissionError, KeyError, TypeError):
                # 不把异常正文/原生私有内容反射给 learner。
                reasons.append("evidence_conversion_or_certification_rejected")
        if not ids:
            reasons.append("no_registered_claims")
        return self._event(attempt_id, "pending", ";".join(sorted(set(reasons))),
                           charged_cost=cost["charged_cost"], updates=updates)

    def to_dict(self):
        return dict(schema_version=VERSION, manifest_sha256=self.producer.manifest_sha256,
                    knowledge_evolution=self.evolution.to_dict(),
                    mechanisms=deepcopy(self.mechanisms), events=deepcopy(self.events))

    @classmethod
    def from_dict(cls, value, *, authority):
        if (type(value) is not dict or set(value) != {"schema_version", "manifest_sha256",
                "knowledge_evolution", "mechanisms", "events"} or value["schema_version"] != VERSION):
            raise ValueError("完整 v6 checkpoint 必需，不能导入历史 shadow 状态")
        if value["manifest_sha256"] != authority.manifest_sha256:
            raise PermissionError("checkpoint 与独立可信回执来源不符")
        obj = cls(authority, value["knowledge_evolution"]["config"])
        obj.evolution = KnowledgeEvolutionV2.from_dict(
            value["knowledge_evolution"], authorities=[authority.authority])
        if set(value["mechanisms"]) != set(obj.evolution.mechanisms):
            raise ValueError("机制声明与核心状态不一致")
        for key, raw in value["mechanisms"].items():
            mechanism = Mechanism(**raw)
            specs = claim_specs(mechanism)
            if mechanism.id != key or tuple(s["id"] for s in specs) != obj.evolution.mechanisms[key]:
                raise ValueError("恢复声明的必需原子命题改变")
            for spec in specs:
                if {k: v for k, v in spec.items() if k != "id"} != obj.evolution.claims[spec["id"]]:
                    raise ValueError("恢复声明的精确阈值/上下文改变")
            obj.mechanisms[key] = mechanism_dto(mechanism)
        if type(value["events"]) is not list:
            raise ValueError("公开待办原因日志必需")
        reasons = {"budget_insufficient_for_worst_case", "executed_probe_budget_violation",
                   "invalid_mechanism_selection", "probe_execution_failed", "different_target",
                   "control_preconditions_not_met", "intervention_does_not_negate_exact_predicate",
                   "other_preconditions_not_held", "whole_window_assignment_not_held",
                   "hold_role_verifier_missing", "development_not_admissible",
                   "evidence_conversion_or_certification_rejected", "no_registered_claims"}
        remaining = obj.evolution.config["budget"]
        paid = set()
        for event in value["events"]:
            if type(event) is not dict or set(event) != {"attempt_id", "status", "reason", "charged_cost", "updates", "budget_remaining"}:
                raise ValueError("待办日志字段非法")
            public_tree(event)
            count(event["charged_cost"], "事件物理成本")
            if (event["status"] not in {"not_executed", "pending", "stopped"}
                    or type(event["reason"]) is not str or not event["reason"]
                    or set(event["reason"].split(";")) - reasons
                    or type(event["updates"]) is not list):
                raise ValueError("未知待办原因或状态")
            if event["attempt_id"] is None:
                if event["status"] != "not_executed" or event["charged_cost"] or event["updates"]:
                    raise ValueError("未执行事件不得产生实际成本/更新")
            else:
                receipt = authority.verified_attempt(event["attempt_id"]).to_dict()
                if event["charged_cost"] not in (0, receipt["cost"]) or (
                        event["charged_cost"] and event["attempt_id"] in paid):
                    raise ValueError("成本事件与可信物理回执不符或重复计费")
                if event["charged_cost"]:
                    paid.add(event["attempt_id"])
            remaining -= event["charged_cost"]
            if type(event["budget_remaining"]) not in (int, float) or event["budget_remaining"] != remaining:
                raise ValueError("待办历史预算与实际一次计费不同")
            for update in event["updates"]:
                if (type(update) is not dict or set(update) != {"claim_id", "observation", "pending_reason", "counted", "duplicate"}
                        or update["claim_id"] not in obj.evolution.claims or update["observation"] != "bottom"
                        or update["pending_reason"] not in reasons | {"temporal_contrast_not_available"}
                        or type(update["counted"]) is not bool or update["counted"]
                        or type(update["duplicate"]) is not bool):
                    raise ValueError("development 更新日志字段非法或提升权限")
        if remaining != obj.evolution.budget_remaining:
            raise ValueError("成本事件与核心预算不一致")
        obj.events = deepcopy(value["events"])
        if canonical(obj.to_dict()) != canonical(value):
            raise ValueError("checkpoint 恢复不一致")
        return obj

    def save_checkpoint(self, path):
        """新文件专用；独立回执归档和此 SHA 由可信驱动单独保存。"""
        path = Path(path)
        payload = canonical(self.to_dict()).encode()
        with path.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def load_checkpoint(cls, path, *, expected_sha256, authority):
        digest(expected_sha256, "checkpoint SHA")
        payload = Path(path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected_sha256:
            raise PermissionError("checkpoint 完整性与可信驱动绑定不符")
        return cls.from_dict(json.loads(payload), authority=authority)
