"""受控 Crafter 开发探针；私有世界构造和公开行动严格分离。

只允许 development_cost_calibration。证书不能进入 confirmation；不读取配方。
负结论只来自同一受控状态、17 个公开动作、一步窗口的完整真实枚举。
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

from experiments.crafter_knowledge_protocol_v1 import PUBLIC_ITEMS, public_packet, reject_hidden


SCOPE = {"environment": "crafter", "version": "1.8.3", "regime": "controlled_atomic_recipe_v2", "window_steps": 1}
ACTION_NAMES = (
    "noop", "move_left", "move_right", "move_up", "move_down", "do", "sleep",
    "place_stone", "place_table", "place_furnace", "place_plant", "make_wood_pickaxe",
    "make_stone_pickaxe", "make_iron_pickaxe", "make_wood_sword", "make_stone_sword", "make_iron_sword",
)
TARGETS = frozenset({"wood_sword", "wood_pickaxe", "stone_pickaxe"})


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@dataclass
class ExecutionLedger:
    limits: dict[str, int]
    output: Path | None = None
    frames: Path | None = None
    counts: dict[str, int] = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)

    def __post_init__(self):
        for value in self.limits.values():
            if type(value) is not int or value < 0:
                raise ValueError("预算必须为非负严格整数")

    def begin(self, kind: str, scene_id: str, **metadata) -> dict:
        if kind not in self.limits:
            raise ValueError(f"未声明成本种类：{kind}")
        if self.counts.get(kind, 0) >= self.limits[kind]:
            raise RuntimeError(f"预算耗尽：{kind}")
        self.counts[kind] = self.counts.get(kind, 0) + 1
        row = {"attempt_id": f"attempt_{len(self.rows):06d}", "kind": kind, "scene_id": scene_id,
               "role": "development", "completed": False, **metadata}
        self.rows.append(row)
        self._write({"event": "begin", **row})
        return row

    def finish(self, row: dict, started: float, **metadata) -> None:
        row.update(completed=True, seconds=time.perf_counter() - started, **metadata)
        self._write({"event": "finish", **row})

    def _write(self, row: dict) -> None:
        if self.output is not None:
            with self.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

    def summary(self) -> dict:
        seconds = {}
        for row in self.rows:
            seconds[row["kind"]] = seconds.get(row["kind"], 0.) + row.get("seconds", 0.)
        return {"limits": self.limits, "attempted": self.counts,
                "completed": {k: sum(r["completed"] for r in self.rows if r["kind"] == k) for k in self.limits},
                "seconds_by_kind": seconds, "parameter_updates": 0,
                "confirmation_accesses": 0, "final_downstream_accesses": 0}

    def archive_public(self, packet: dict, attempt_id: str, scene_id: str) -> None:
        if self.frames is None:
            return
        import numpy as np
        started = time.perf_counter()
        frame = self.frames / f"{attempt_id}.npy"
        with frame.open("xb") as handle:
            np.save(handle, packet["rgb"], allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        self._write({"event": "public_observation", "attempt_id": attempt_id, "scene_id": scene_id,
                     "rgb_file": frame.name, "rgb_sha256": hashlib.sha256(frame.read_bytes()).hexdigest(),
                     "inventory": packet["inventory"], "nearby": packet["nearby"],
                     "archive_seconds": time.perf_counter() - started})


def validate_scene(scene: dict) -> None:
    if scene.get("role") != "development":
        raise PermissionError("本版本只允许开发校准，其他分区封存")
    if scene.get("target_item") not in TARGETS:
        raise ValueError("目标超出受控范围")
    offset = tuple(scene["table_offset"])
    if offset not in {(-1, 0), (1, 0), (0, -1), (0, 1)}:
        raise ValueError("开发场景 table 必须处于预定基数邻格")
    if tuple(scene["player_facing"]) not in {(-1, 0), (1, 0), (0, -1), (0, 1)}:
        raise ValueError("非法初始朝向")
    inventory = scene["initial_inventory"]
    if any(type(value) is not int or not 0 <= value <= 9 for value in inventory.values()):
        raise ValueError("非法初始库存")
    if any(inventory.get(item, 0) for item in TARGETS):
        raise ValueError("目标必须尚未成立，木镐为0确保石块在一步内不能被采集")


def validate_intervention(intervention: dict) -> None:
    if not isinstance(intervention, dict):
        raise ValueError("干预必须为声明字典")
    kind = intervention.get("kind")
    if kind == "inventory":
        if set(intervention) != {"kind", "item", "value"} or intervention["item"] not in {"wood", "stone"} or type(intervention["value"]) is not int or not 0 <= intervention["value"] <= 3:
            raise ValueError("非法资源干预")
    elif kind == "table_nearby":
        if set(intervention) != {"kind"}:
            raise ValueError("非法邻近干预字段")
    else:
        raise ValueError("未实现的干预")


class PublicPrimitiveExecutor:
    """所有组/探针复用同一个执行实现；调用方只能传公开动作字符串。"""

    def execute(self, world: "ControlledWorld", action_name: str) -> dict:
        if action_name not in ACTION_NAMES:
            raise ValueError("动作不在公开集合")
        return world.public_step(action_name)


class ControlledWorld:
    """实验适配器持有原生句柄；规划器和 learner 不接收此对象。"""

    def __init__(self, scene: dict, ledger: ExecutionLedger, grounder: Any,
                 executor: PublicPrimitiveExecutor, *, intervention: dict | None = None):
        validate_scene(scene)
        if intervention is not None:
            validate_intervention(intervention)
        import crafter
        from crafter import objects
        self.scene = deepcopy(scene)
        self.ledger = ledger
        self.grounder = grounder
        self.executor = executor
        scene_id = scene["scene_id"]
        construction = ledger.begin("construct", scene_id)
        started = time.perf_counter()
        self._native = crafter.Env(area=(9, 9), seed=scene["seed"], reward=False, length=32)
        if tuple(self._native.action_names) != ACTION_NAMES:
            raise ValueError("原生公开动作集合变更")
        ledger.finish(construction, started)
        reset = ledger.begin("reset", scene_id)
        started = time.perf_counter()
        self._native.reset()
        ledger.finish(reset, started)
        rebuild = ledger.begin("controlled_rebuild", scene_id)
        started = time.perf_counter()
        world = self._native._world
        world.reset(seed=scene["seed"])
        for x in range(9):
            for y in range(9):
                world[(x, y)] = "stone" if x in {0, 8} or y in {0, 8} else "grass"
        player = objects.Player(world, (4, 4))
        player.facing = tuple(scene["player_facing"])  # 仅初态构造；执行期不写 facing。
        for item, count in scene["initial_inventory"].items():
            if item not in player.inventory:
                raise ValueError("初态有非公开库存字段")
            player.inventory[item] = count
        world.add(player)
        self._native._player = player
        self._native._last_health = player.health
        dx, dy = scene["table_offset"]
        self._near = (4 + dx, 4 + dy)
        self._far = (4 + 2 * dx, 4 + 2 * dy)
        world[self._near] = "table"
        world[self._far] = "stone"
        if intervention:
            kind = intervention.get("kind")
            if kind == "inventory":
                if set(intervention) != {"kind", "item", "value"} or intervention["item"] not in {"wood", "stone"} or type(intervention["value"]) is not int or not 0 <= intervention["value"] <= 3:
                    raise ValueError("非法资源干预")
                player.inventory[intervention["item"]] = intervention["value"]
            elif kind == "table_nearby":
                if set(intervention) != {"kind"}:
                    raise ValueError("非法邻近干预字段")
                world[self._near], world[self._far] = "stone", "table"
            else:
                raise ValueError("未实现的干预")
        self._native._update_time()
        self._done = False
        self._public = public_packet(self._native._obs(), {})
        self._with_facts()
        ledger.finish(rebuild, started, initial_time_updates=1,
                      internal_native_constructor_world_resets=None,
                      note="只记录显式受控重建，原生构造的内部World.reset未插桩")

    def _with_facts(self):
        grounded = self.grounder.observe(self._public["rgb"])
        self._public["nearby"] = {"table": grounded["table_nearby"]}
        self._public["grounding"] = grounded

    def observation(self) -> dict:
        return deepcopy(self._public)

    def public_step(self, action_name: str) -> dict:
        if self._done:
            raise RuntimeError("环境已结束，禁止隐式reset")
        row = self.ledger.begin("env_step", self.scene["scene_id"], action=action_name)
        started = time.perf_counter()
        before_tick = self._native._step
        rgb, reward, done, info = self._native.step(ACTION_NAMES.index(action_name))
        self._done = bool(done)
        self.ledger.finish(row, started, native_step_delta=self._native._step - before_tick,
                           world_tick_delta=1, done=self._done)
        self._public = public_packet(rgb, info)
        self._public.update(reward=float(reward), done=self._done)
        self._with_facts()
        self.ledger.archive_public(self._public, row["attempt_id"], self.scene["scene_id"])
        return self.observation()

    def clone(self) -> "ControlledWorld":
        row = self.ledger.begin("clone", self.scene["scene_id"])
        started = time.perf_counter()
        result = object.__new__(ControlledWorld)
        result.scene = deepcopy(self.scene)
        result.ledger, result.grounder, result.executor = self.ledger, self.grounder, self.executor
        result._native = deepcopy(self._native)
        result._done = self._done
        result._near, result._far = self._near, self._far
        result._public = deepcopy(self._public)
        self.ledger.finish(row, started)
        return result

    def _audit_signature(self) -> dict:
        world, player = self._native._world, self._native._player
        materials = [[str(world[(x, y)][0]) for y in range(9)] for x in range(9)]
        return {"materials": materials, "walkability": [[material in {"grass", "sand", "path"} for material in column] for column in materials],
                "objects": [(type(obj).__name__, tuple(map(int, obj.pos))) for obj in world.objects],
                "inventory": dict(player.inventory), "position": tuple(map(int, player.pos)),
                "facing": tuple(map(int, player.facing)), "tick": self._native._step,
                "daylight": float(world.daylight), "sleeping": player.sleeping,
                "life_counters": [player._hunger, player._thirst, player._fatigue, player._recover],
                "rng": canonical_hash([world.random.get_state()[0], world.random.get_state()[1].tolist(), *world.random.get_state()[2:]])}

    def close(self):
        close = getattr(self._native, "close", None)
        if callable(close):
            close()


def compare_intervention(control: dict, ablated: dict, intervention: dict) -> dict:
    """只在适配器/审计侧调用；返回差异合格标记，不返回私有材料图。"""
    validate_intervention(intervention)
    common = ("walkability", "objects", "position", "facing", "tick", "daylight", "sleeping", "life_counters", "rng")
    checks = {key + "_unchanged": control[key] == ablated[key] for key in common}
    inventory_before, inventory_after = control["inventory"], ablated["inventory"]
    if intervention["kind"] == "inventory":
        item = intervention["item"]
        checks["only_requested_inventory_change"] = all(inventory_before[k] == inventory_after[k] for k in inventory_before if k != item) and inventory_after[item] == intervention["value"]
        checks["materials_unchanged"] = control["materials"] == ablated["materials"]
    else:
        changes = [(left, right) for cs, ats in zip(control["materials"], ablated["materials"]) for left, right in zip(cs, ats) if left != right]
        checks["inventory_unchanged"] = inventory_before == inventory_after
        checks["only_table_stone_swap"] = sorted(changes) == [("stone", "table"), ("table", "stone")]
        checks["wood_pickaxe_absent_for_one_step_do_comparability"] = inventory_before.get("wood_pickaxe") == 0
    return {"checks": checks, "legal_and_comparable": all(checks.values()),
            "scope_limit": "无敌怪受控房间、木镐初始0、原生17动作、一步窗口；不外推多步自然世界",
            "before_fingerprint": canonical_hash(control), "after_fingerprint": canonical_hash(ablated)}


def exhaustive_one_step(world: ControlledWorld, target_item: str) -> dict:
    """从相同状态逐个执行全部公开动作；成功可提前返回见证。"""
    before = world.observation()
    if before["inventory"] is None or before["inventory"].get(target_item) != 0:
        return {"outcome": "UNKNOWN", "reason": "initial_target_not_public_false", "exhaustive": False, "actions_tested": []}
    action_order = [f"make_{target_item}", *[a for a in ACTION_NAMES if a != f"make_{target_item}"]]
    seen = []
    final_observation = None
    baseline_fingerprint = canonical_hash(world._audit_signature())
    for action in action_order:
        candidate = world.clone()
        try:
            if canonical_hash(candidate._audit_signature()) != baseline_fingerprint:
                raise RuntimeError("副本状态不一致")
            observation = candidate.executor.execute(candidate, action)
            seen.append(action)
            final_observation = observation
            count = (observation.get("inventory") or {}).get(target_item)
            if type(count) is not int or count < 0:
                return {"outcome": "UNKNOWN", "reason": "public_target_missing_during_enumeration",
                        "exhaustive": False, "actions_tested": seen}
            if count > 0:
                return {"outcome": "FOUND", "reason": "public_one_step_witness", "exhaustive": False,
                        "actions_tested": seen, "public_after": _public_facts(observation)}
        finally:
            candidate.close()
    return {"outcome": "PROVEN_UNREACHABLE", "reason": "all_17_native_actions_from_identical_state_exhausted",
            "exhaustive": True, "actions_tested": seen,
            "public_after": _public_facts(final_observation), "window_steps": 1,
            "state_space_scope": "exact_initial_controlled_state_all_native_actions_H1"}


def _public_facts(packet: dict) -> dict:
    return {"inventory": packet["inventory"], "nearby": packet["nearby"]}


def run_probe(scene: dict, intervention: dict, *, ledger: ExecutionLedger, grounder: Any,
              executor: PublicPrimitiveExecutor, mode: str = "development_cost_calibration",
              world_factory: Callable = ControlledWorld) -> dict:
    validate_scene(scene)
    validate_intervention(intervention)
    if mode != "development_cost_calibration":
        raise PermissionError("本版本不开放confirmation或正式探针")
    probe = ledger.begin("probe", scene["scene_id"], intervention=intervention)
    started = time.perf_counter()
    control = ablated = None
    try:
        control = world_factory(scene, ledger, grounder, executor)
        ablated = world_factory(scene, ledger, grounder, executor, intervention=intervention)
        before_control = executor.execute(control, "noop")
        before_ablated = executor.execute(ablated, "noop")
        audit = compare_intervention(control._audit_signature(), ablated._audit_signature(), intervention)
        control_after = executor.execute(control, f"make_{scene['target_item']}")
        control_found = control_after["inventory"].get(scene["target_item"], 0) > 0
        if audit["legal_and_comparable"] and control_found:
            verified = exhaustive_one_step(ablated, scene["target_item"])
        else:
            verified = {"outcome": "UNKNOWN", "exhaustive": False, "actions_tested": [],
                        "reason": "control_not_found_or_intervention_confounded"}
        certainty = all(type(value) is bool for value in (
            before_control["nearby"]["table"], before_ablated["nearby"]["table"]))
        if intervention["kind"] == "table_nearby":
            certainty = certainty and before_control["nearby"]["table"] is True and before_ablated["nearby"]["table"] is False
        else:
            certainty = certainty and before_ablated["inventory"].get(intervention["item"]) == intervention["value"]
        validity = "valid" if audit["legal_and_comparable"] and control_found and certainty else "confounded" if not audit["legal_and_comparable"] else "unknown"
        if validity != "valid":
            verified["outcome"] = "UNKNOWN"
        certificate = {
            "certificate_version": "controlled_probe_v2", "mode": mode, "role": "development",
            "admissible_for_confirmation": False, "formal_result": False,
            "scope": SCOPE, "scene_id": scene["scene_id"], "base_world_id": scene["base_world_id"],
            "target_item": scene["target_item"],
            "probe_id": f"probe:{scene['scene_id']}:{canonical_hash(intervention)[:12]}",
            "intervention": intervention, "control_found": control_found, "validity": validity,
            "outcome": verified["outcome"], "reason": verified["reason"],
            "window_steps": 1, "proof_complete": verified.get("exhaustive", False),
            "public_before_control": _public_facts(before_control),
            "public_before_ablated": _public_facts(before_ablated),
            "public_after_control": _public_facts(control_after),
            "public_after_ablated": verified.get("public_after"),
            "proof_summary": {"action_count": len(verified["actions_tested"]), "native_action_set_sha256": canonical_hash(list(ACTION_NAMES)),
                              "all_actions_exhausted": verified.get("exhaustive", False),
                              "scope": "exact_controlled_state_H1"},
            "legality_audit": audit,
        }
        certificate["certificate_sha256"] = canonical_hash(certificate)
        ledger.finish(probe, started, validity=validity, outcome=certificate["outcome"])
        return certificate
    finally:
        if control is not None:
            control.close()
        if ablated is not None:
            ablated.close()


def validate_certificate(certificate: dict, *, for_confirmation: bool = False) -> None:
    """校验已绑定生产者的证书结构；digest 是完整性校验，不替代进程信任。"""
    if for_confirmation:
        raise PermissionError("开发证书不能进入confirmation")
    reject_hidden(certificate)
    fields = {"certificate_version", "mode", "role", "admissible_for_confirmation", "formal_result", "scope", "scene_id", "base_world_id", "target_item", "probe_id", "intervention", "control_found", "validity", "outcome", "reason", "window_steps", "proof_complete", "public_before_control", "public_before_ablated", "public_after_control", "public_after_ablated", "proof_summary", "legality_audit", "certificate_sha256"}
    if set(certificate) != fields or certificate["certificate_version"] != "controlled_probe_v2" or certificate["target_item"] not in TARGETS:
        raise ValueError("证书字段不在版本白名单")
    validate_intervention(certificate["intervention"])
    for field_name in ("public_before_control", "public_before_ablated", "public_after_control", "public_after_ablated"):
        snapshot = certificate[field_name]
        if snapshot is None and field_name == "public_after_ablated" and certificate["outcome"] == "UNKNOWN":
            continue
        if not isinstance(snapshot, dict) or set(snapshot) != {"inventory", "nearby"}:
            raise ValueError("公开证书快照字段非法")
        inventory, nearby = snapshot["inventory"], snapshot["nearby"]
        if not isinstance(inventory, dict) or set(inventory) - PUBLIC_ITEMS or any(type(v) is not int or not 0 <= v <= 9 for v in inventory.values()):
            raise ValueError("公开证书库存缺失或非法")
        if set(nearby) != {"table"} or not (type(nearby["table"]) is bool or nearby["table"] == "unknown"):
            raise ValueError("公开证书邻近事实非法")
    legality = certificate["legality_audit"]
    if set(legality) != {"checks", "legal_and_comparable", "scope_limit", "before_fingerprint", "after_fingerprint"} or type(legality["legal_and_comparable"]) is not bool or not legality["checks"] or any(type(v) is not bool for v in legality["checks"].values()):
        raise ValueError("合法性审计结构非法")
    if certificate.get("role") != "development" or certificate.get("mode") != "development_cost_calibration" or certificate.get("admissible_for_confirmation") is not False or certificate.get("formal_result") is not False:
        raise ValueError("证书角色或权限不匹配")
    if certificate.get("scope") != SCOPE or type(certificate.get("window_steps")) is not int or certificate["window_steps"] != 1:
        raise ValueError("证书超出固定一步范围")
    claimed = certificate.get("certificate_sha256")
    if claimed != canonical_hash({k: v for k, v in certificate.items() if k != "certificate_sha256"}):
        raise ValueError("证书完整性校验失败")
    outcome, validity = certificate.get("outcome"), certificate.get("validity")
    if outcome not in {"FOUND", "PROVEN_UNREACHABLE", "UNKNOWN"} or validity not in {"valid", "invalid", "confounded", "unknown"}:
        raise ValueError("非法结果或合法性类型")
    if outcome != "UNKNOWN" and (validity != "valid" or certificate.get("control_found") is not True or certificate.get("legality_audit", {}).get("legal_and_comparable") is not True):
        raise ValueError("结果缺少合格对照或合法性证明")
    if outcome != "UNKNOWN":
        target = certificate["target_item"]
        if certificate["public_before_control"]["inventory"].get(target) != 0 or certificate["public_before_ablated"]["inventory"].get(target) != 0 or certificate["public_after_control"]["inventory"].get(target, 0) < 1:
            raise ValueError("证书对照与公开目标事实冲突")
        after_count = certificate["public_after_ablated"]["inventory"].get(target)
        if type(after_count) is not int or (after_count > 0) != (outcome == "FOUND"):
            raise ValueError("证书结果与公开目标事实冲突")
    proof = certificate.get("proof_summary", {})
    if outcome == "PROVEN_UNREACHABLE" and (certificate.get("proof_complete") is not True or proof.get("all_actions_exhausted") is not True or type(proof.get("action_count")) is not int or proof["action_count"] != len(ACTION_NAMES) or proof.get("native_action_set_sha256") != canonical_hash(list(ACTION_NAMES))):
        raise ValueError("不可达结论缺少全部17原生动作的一步穷尽保证")
