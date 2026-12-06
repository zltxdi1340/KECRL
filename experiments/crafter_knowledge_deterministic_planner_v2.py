"""只使用公开 Capability 事实的确定性 Crafter 反向链式规划器。

同一无状态实例服务四个实验组。它不构造环境、不修改知识、不加载配方，
也不通过规划失败推断环境不可达；原生动作由外部固定执行器执行。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from typing import Any, Mapping, Sequence

from src.knowledge.contracts import KnowledgeBank, Mechanism


FALLBACK_ACTIONS = ("noop", "move_left", "move_right", "move_up", "move_down")
SCHEMA_ITEMS = frozenset({"wood", "stone", "wood_pickaxe", "wood_sword", "stone_pickaxe"})
PUBLIC_ITEMS = frozenset({
    "health", "food", "drink", "energy", "sapling", "wood", "stone", "coal",
    "iron", "diamond", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
    "wood_sword", "stone_sword", "iron_sword",
})
FORBIDDEN_KEYS = frozenset({
    "semantic", "player_pos", "world", "_world", "_player", "world_object_setup",
    "recipe", "recipes", "oracle_truth", "oracle_path", "planner_path",
    "policy", "policy_params", "gradient", "trajectory", "diagnostics",
    "module_performance", "skill_success_rate",
})


@dataclass(frozen=True)
class PlanDecision:
    action_name: str | None
    reason: str
    subgoals: tuple[dict, ...]
    next_fallback_index: int
    knowledge_ids: tuple[str, ...]
    goal_status: str
    admission: str
    expansions: int

    def to_dict(self) -> dict:
        return asdict(self)


def _reject_private(value: Any) -> None:
    if isinstance(value, Mapping):
        if FORBIDDEN_KEYS.intersection(value):
            raise ValueError("规划输入含私有或技能侧字段")
        for item in value.values():
            _reject_private(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _reject_private(item)


def _fact(fact: Mapping[str, Any]) -> dict:
    if not isinstance(fact, Mapping):
        raise ValueError("Capability 必须是映射")
    _reject_private(fact)
    if fact.get("name") == "inventory_at_least":
        if set(fact) != {"name", "item", "threshold"} or fact["item"] not in SCHEMA_ITEMS or type(fact["threshold"]) is not int or fact["threshold"] not in (1, 2, 3):
            raise ValueError("库存 Capability 超出冻结 Schema")
    elif fact.get("name") == "nearby":
        if set(fact) != {"name", "object"} or fact["object"] != "table":
            raise ValueError("邻近 Capability 超出冻结 Schema")
    else:
        raise ValueError("不支持的 Capability Schema")
    return dict(fact)


def _key(fact: Mapping[str, Any]) -> str:
    return json.dumps(dict(fact), sort_keys=True, separators=(",", ":"))


def _fact_priority(fact: Mapping[str, Any]) -> tuple:
    # 优先处理库存，再处理邻近；物品/数量的平局按公开名称排序。
    if fact["name"] == "inventory_at_least":
        return (0, fact["item"], fact["threshold"])
    return (1, fact["object"], 0)


def _facts(public_facts: Mapping[str, Any]) -> dict:
    if not isinstance(public_facts, Mapping):
        raise ValueError("公开事实必须是映射")
    _reject_private(public_facts)
    if set(public_facts) - {"inventory", "nearby"}:
        raise ValueError("公开事实包含未准入字段")
    inventory = public_facts.get("inventory")
    if inventory is not None:
        if not isinstance(inventory, Mapping) or set(inventory) - PUBLIC_ITEMS:
            raise ValueError("库存字段不在公开白名单")
        if any(value is not None and (type(value) is not int or not 0 <= value <= 9) for value in inventory.values()):
            raise ValueError("库存值必须为整数或 unknown(None)")
    nearby = public_facts.get("nearby", {})
    if not isinstance(nearby, Mapping) or set(nearby) - {"table"}:
        raise ValueError("邻近字段不在公开白名单")
    if any(value is not None and type(value) is not bool and value != "unknown" for value in nearby.values()):
        raise ValueError("邻近事实必须为 True/False/unknown")
    return {"inventory": None if inventory is None else dict(inventory), "nearby": dict(nearby)}


def _value(facts: Mapping[str, Any], fact: Mapping[str, Any]) -> bool | None:
    if fact["name"] == "nearby":
        value = facts["nearby"].get(fact["object"])
        return value if type(value) is bool else None
    count = (facts["inventory"] or {}).get(fact["item"])
    return None if count is None else count >= fact["threshold"]


@dataclass(frozen=True)
class _Search:
    action: str | None
    reason: str
    blockers: tuple[dict, ...] = ()
    knowledge_ids: tuple[str, ...] = ()


class DeterministicCrafterPlanner:
    """固定算法、固定平局规则；全部可变搜索状态都在单次 plan 调用内。"""

    def __init__(self, action_names: Sequence[str], environment_scope: Mapping[str, Any], max_expansions: int = 64):
        if type(max_expansions) is not int or max_expansions < 1:
            raise ValueError("搜索预算必须为正整数")
        if not isinstance(action_names, (list, tuple)) or not action_names or any(type(a) is not str for a in action_names) or len(set(action_names)) != len(action_names):
            raise ValueError("动作定义必须是无重复公开字符串序列")
        if not set(FALLBACK_ACTIONS) <= set(action_names):
            raise ValueError("动作定义缺少固定回退动作")
        if not isinstance(environment_scope, Mapping) or not environment_scope:
            raise ValueError("必须显式指定环境范围")
        _reject_private(environment_scope)
        if any(type(key) is not str or type(value) not in (str, int, bool) for key, value in environment_scope.items()):
            raise ValueError("环境范围只接受公开标量元数据")
        self.action_names = tuple(action_names)
        self.environment_scope = dict(environment_scope)
        self.max_expansions = max_expansions

    def _public_action(self, target: Mapping[str, Any]) -> str | None:
        # 只依据公开命令名分发；不包含资源、配方或合法性答案。
        action = "place_table" if target["name"] == "nearby" else f"make_{target['item']}"
        return action if action in self.action_names else None

    def plan(self, target: Mapping[str, Any], public_facts: Mapping[str, Any],
             mechanisms: KnowledgeBank | Sequence[Mechanism] | None = None, *,
             ablation: bool = False, fallback_index: int = 0,
             allow_public_goal_attempt: bool = False) -> PlanDecision:
        if type(ablation) is not bool or type(allow_public_goal_attempt) is not bool:
            raise ValueError("实验准入标记必须是布尔值")
        if type(fallback_index) is not int or fallback_index < 0:
            raise ValueError("回退索引必须为非负整数")
        target = _fact(target)
        facts = _facts(public_facts)
        index = fallback_index % len(FALLBACK_ACTIONS)
        goal_value = _value(facts, target)
        goal_status = "achieved" if goal_value is True else "not_achieved" if goal_value is False else "unknown"
        if goal_value is True:
            return PlanDecision(None, "goal_observed_complete", (), index, (), goal_status, "none", 0)
        if goal_value is None:
            return PlanDecision(FALLBACK_ACTIONS[index], "goal_observation_unknown", (target,), (index + 1) % len(FALLBACK_ACTIONS), (), goal_status, "none", 0)
        if allow_public_goal_attempt and self._public_action(target) is not None:
            return PlanDecision(self._public_action(target), "explicit_public_goal_action_attempt", (), index, (), goal_status, "public_action_affordance", 0)
        if isinstance(mechanisms, KnowledgeBank):
            if ablation:
                raise ValueError("无验证消融必须传入显式隔离 Mechanism 序列，不能绕过 Bank 的确认过滤")
            bank = mechanisms
            sequence = None
        elif mechanisms is None or isinstance(mechanisms, (list, tuple)):
            bank = None
            sequence = () if mechanisms is None else tuple(mechanisms)
            if any(not isinstance(m, Mechanism) for m in sequence):
                raise ValueError("知识视图只能包含既有 Mechanism 合约")
        else:
            raise ValueError("知识视图必须为既有 KnowledgeBank、Mechanism 序列或 None")
        expansions = 0

        def candidates(goal: dict) -> list[Mechanism]:
            current_facts = []
            for item, count in sorted((facts["inventory"] or {}).items()):
                if count is not None and count > 0 and item in SCHEMA_ITEMS:
                    current_facts.append({"name": "inventory_at_least", "item": item, "threshold": min(3, count)})
            if facts["nearby"].get("table") is True:
                current_facts.append({"name": "nearby", "object": "table"})
            source = bank.retrieve_mechanisms(goal, tuple(current_facts), dict(self.environment_scope)) if bank else sequence
            selected = {}
            for mechanism in source:
                if not isinstance(mechanism, Mechanism):
                    raise ValueError("Bank 返回了非 Mechanism 对象")
                admitted = mechanism.cognitive_status == "confirmed" or (ablation and mechanism.cognitive_status in {"candidate", "testing"})
                if not admitted or mechanism.target != goal:
                    continue
                _reject_private(mechanism.reference_time)
                _reject_private(mechanism.applicability_scope)
                if not mechanism.applicability_scope or any(self.environment_scope.get(k) != v for k, v in mechanism.applicability_scope.items()):
                    continue
                _fact(mechanism.target)
                for parent in (*mechanism.p_start, *mechanism.p_hold):
                    _fact(parent)
                if mechanism.id in selected:
                    previous = selected[mechanism.id]
                    if (previous.p_start, previous.p_hold, previous.target, previous.applicability_scope) != (mechanism.p_start, mechanism.p_hold, mechanism.target, mechanism.applicability_scope):
                        raise ValueError("同一机制 ID 对应冲突定义")
                selected[mechanism.id] = mechanism
            def priority(mechanism):
                parents = {_key(p): p for p in (*mechanism.p_start, *mechanism.p_hold)}.values()
                values = [_value(facts, p) for p in parents]
                return (sum(v is not True for v in values), sum(v is None for v in values), len(values), mechanism.id)
            return sorted(selected.values(), key=priority)

        def search(goal: dict, stack: tuple[str, ...]) -> _Search:
            nonlocal expansions
            value = _value(facts, goal)
            if value is True:
                return _Search(None, "already_observed")
            if value is None:
                return _Search(None, "precondition_observation_unknown", (goal,))
            key = _key(goal)
            if key in stack:
                return _Search(None, "dependency_cycle", (goal,))
            if expansions >= self.max_expansions:
                return _Search(None, "planning_budget_exhausted", (goal,))
            expansions += 1
            options = candidates(goal)
            if not options:
                return _Search(None, "no_admitted_mechanism", (goal,))
            blockers, considered = {}, set()
            reason = "no_public_primitive_for_target"
            for mechanism in options:
                considered.add(mechanism.id)
                parents = sorted({_key(p): dict(p) for p in (*mechanism.p_start, *mechanism.p_hold)}.values(), key=_fact_priority)
                unresolved = False
                for parent in parents:
                    if _value(facts, parent) is True:
                        continue
                    result = search(parent, stack + (key,))
                    if result.action is not None:
                        return _Search(result.action, "execute_prerequisite", result.blockers, (mechanism.id,) + result.knowledge_ids)
                    unresolved = True
                    reason = result.reason
                    considered.update(result.knowledge_ids)
                    for blocker in result.blockers:
                        blockers[_key(blocker)] = dict(blocker)
                if not unresolved:
                    action = self._public_action(goal)
                    if action is not None:
                        return _Search(action, "execute_admitted_mechanism", (), (mechanism.id,))
                    blockers[key] = dict(goal)
            return _Search(None, reason, tuple(sorted(blockers.values(), key=_fact_priority)), tuple(sorted(considered)))

        result = search(target, ())
        admission = "unverified_ablation" if ablation else "confirmed" if result.knowledge_ids else "none"
        if result.action is not None:
            return PlanDecision(result.action, result.reason, result.blockers, index, result.knowledge_ids, goal_status, admission, expansions)
        return PlanDecision(FALLBACK_ACTIONS[index], result.reason, result.blockers,
                            (index + 1) % len(FALLBACK_ACTIONS), result.knowledge_ids,
                            goal_status, admission, expansions)
