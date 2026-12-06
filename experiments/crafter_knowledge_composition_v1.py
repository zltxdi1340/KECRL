"""固定多步规划器。作业从公开 RGB、库存、目标和机制视图规划。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace

from experiments.crafter_knowledge_controlled_probe_v2 import ACTION_NAMES
from experiments.crafter_knowledge_deterministic_planner_v2 import (
    FALLBACK_ACTIONS, DeterministicCrafterPlanner,
)
from experiments.crafter_knowledge_formal_producer_v1 import (
    initial_candidate, initial_error, inventory, relation, scope,
)
from src.environments.crafter_public_grounding_v2 import PLAYER_CELL, TILE_PIXELS


WALKABLE = {"grass", "path", "sand"}
MOVES = {"move_left": (-1, 0), "move_right": (1, 0), "move_up": (0, -1), "move_down": (0, 1)}
OPPORTUNITIES = {"wood": "tree", "stone": "stone"}
TASK_GOALS = ("wood_pickaxe", "stone_pickaxe")
DIAGNOSTIC_ARMS = ("public_fallback", "wood2_view", "wood1_view")


def development_views():
    correct = initial_candidate()
    return {
        "public_fallback": (),
        "wood2_view": tuple(replace(m, cognitive_status="confirmed") for m in (initial_error(), correct)),
        "wood1_view": tuple(replace(m, cognitive_status="confirmed") for m in (relation("wood1_diagnostic", "wood_pickaxe"), correct)),
    }


def _add(left, right):
    return left[0] + right[0], left[1] + right[1]


class RgbLocalMaterials:
    """对相同公开瓦片识别器的局部视野投影，无法识别即未知。"""
    def __init__(self, grounder):
        self.grounder = grounder
        self.cache = {}

    def __call__(self, rgb):
        result = {}
        for y in range(7):
            for x in range(9):
                if (x, y) == PLAYER_CELL:
                    continue
                pixels = rgb[y*TILE_PIXELS:(y+1)*TILE_PIXELS, x*TILE_PIXELS:(x+1)*TILE_PIXELS]
                key = pixels.tobytes()
                if key not in self.cache:
                    self.cache[key] = self.grounder._cell(pixels, x-PLAYER_CELL[0], y-PLAYER_CELL[1])["material"]
                if self.cache[key] is not None:
                    result[x-PLAYER_CELL[0], y-PLAYER_CELL[1]] = self.cache[key]
        return result


@dataclass
class Navigation:
    facing: tuple[int, int]
    origin: tuple[int, int] = (0, 0)
    materials: dict = field(default_factory=dict)
    public_attempts: set = field(default_factory=set)
    fallback_index: int = 0

    def observe(self, local):
        self.materials.update({_add(self.origin, offset): material for offset, material in local.items()})
        self.materials.setdefault(self.origin, "grass")

    def advance(self, action):
        if action in MOVES:
            self.facing = MOVES[action]
            destination = _add(self.origin, self.facing)
            if self.materials.get(destination) in WALKABLE:
                self.origin = destination

    def fallback(self):
        action = FALLBACK_ACTIONS[self.fallback_index % len(FALLBACK_ACTIONS)]
        self.fallback_index += 1
        return action


def _route(state, reached):
    start = (state.origin, state.facing)
    queue, seen = deque([(start, None)]), {start}
    while queue:
        (tile, facing), first = queue.popleft()
        if reached(tile, facing):
            return first
        for action, direction in MOVES.items():
            destination = _add(tile, direction)
            if state.materials.get(destination) not in WALKABLE:
                destination = tile
            candidate = destination, direction
            if candidate not in seen:
                queue.append((candidate, first or action))
                seen.add(candidate)
    return None


def _approach_material(state, material):
    def ready(tile, facing):
        return state.materials.get(_add(tile, facing)) == material
    if ready(state.origin, state.facing):
        return "do"
    return _route(state, ready)


def _approach_table(state):
    tables = [position for position, material in state.materials.items() if material == "table"]
    return _route(state, lambda tile, facing: any(max(abs(tile[0]-x), abs(tile[1]-y)) <= 1 for x, y in tables))


class CompositionPlannerV1:
    """同一规则从条件阈值展开子目标，按公开局部视野寻找采集机会。"""
    def __init__(self, local_materials):
        self.local_materials = local_materials
        self.atomic = DeterministicCrafterPlanner(ACTION_NAMES, scope("native"))

    def action(self, packet, state, knowledge, *, allow_unverified=False):
        state.observe(self.local_materials(packet["rgb"]))
        stock = packet["inventory"]
        goal = next((item for item in TASK_GOALS if stock.get(item, 0) < 1), None)
        if goal is None:
            return None, "goal_complete"
        facts = {"inventory": stock, "nearby": packet["nearby"]}
        target = inventory(goal)
        candidates = [m for m in knowledge if m.target == target and m.applicability_scope == scope("native")
                      and (allow_unverified or m.cognitive_status == "confirmed")]
        if not candidates:
            if goal not in state.public_attempts:
                state.public_attempts.add(goal)
                plan = self.atomic.plan(target, facts, None, allow_public_goal_attempt=True)
                return plan.action_name, plan.reason
            return state.fallback(), "public_fallback"
        relation = min(candidates, key=lambda m: (
            sum(stock.get(p["item"], 0) < p["threshold"] if p["name"] == "inventory_at_least"
                else facts["nearby"]["table"] is not True for p in m.p_start), len(m.p_start), m.id))
        # 固定顺序以同一规则处理石、木和工作台三个公开子目标。
        for item in ("stone", "wood"):
            required = next((p["threshold"] for p in relation.p_start if p.get("item") == item), 0)
            if stock.get(item, 0) < required:
                action = _approach_material(state, OPPORTUNITIES[item])
                return (action, "acquire_" + item) if action else (state.fallback(), "opportunity_not_observed")
        if any(p["name"] == "nearby" for p in relation.p_start) and facts["nearby"]["table"] is not True:
            action = _approach_table(state)
            return (action, "approach_table") if action else (state.fallback(), "table_not_observed")
        plan = self.atomic.plan(target, facts, [relation], ablation=allow_unverified,
                                fallback_index=state.fallback_index)
        if plan.action_name in FALLBACK_ACTIONS:
            state.fallback_index = plan.next_fallback_index
        return plan.action_name, plan.reason
