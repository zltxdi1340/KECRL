"""Offline shortest-path diagnostic for the frozen development composition roster."""
from collections import Counter, deque
from functools import lru_cache

from experiments import crafter_knowledge_skill_bridge_v2_dev3_synthetic as synthetic

p = synthetic.p
DIRS = synthetic.kernel.DIRS


def add(position, offset):
    return position[0] + offset[0], position[1] + offset[1]


def visible(position, target):
    return abs(position[0] - target[0]) <= 4 and abs(position[1] - target[1]) <= 3


def optimal_steps(row, threshold):
    """Use the controlled geometry offline. Policy, support and scoring do not call this."""
    p.require(row['root'] in p.DEV_ROOTS and row['role'] == p.COMPOSITION, 'development composition only')
    board = {(x, y): material for x, y, material in row['tiles']}
    trees = frozenset(point for point, material in board.items() if material == 'tree')
    stone = next(point for point, material in board.items() if material == 'stone')
    table = next(point for point, material in board.items() if material == 'table')
    walls = {point for point, material in board.items() if material == 'water'}

    @lru_cache(None)
    def movements(start, facing, remaining_trees, stone_present):
        blocked = set(remaining_trees) | walls | {table}
        if stone_present:
            blocked.add(stone)
        reached = {(start, facing): 0}
        pending = deque(reached)
        while pending:
            position, heading = pending.popleft()
            cost = reached[position, heading]
            if cost == 11:
                continue
            for direction, offset in enumerate(DIRS):
                destination = add(position, offset)
                if destination in blocked or max(map(abs, destination)) > 4:
                    destination = position
                key = (destination, direction)
                if key not in reached:
                    reached[key] = cost + 1
                    pending.append(key)
        return reached

    @lru_cache(None)
    def remaining(position, facing, wood, pickaxe, has_stone, remaining_trees):
        if not pickaxe:
            goal = 'tree' if wood < threshold else 'forge_wood'
        elif not has_stone:
            goal = 'stone'
        else:
            goal = 'forge_stone' if wood else 'tree'
        targets = remaining_trees if goal == 'tree' else {stone} if goal == 'stone' else {table}
        if not any(visible(position, target) for target in targets):
            return float('inf')
        best = float('inf')
        for (end, heading), cost in movements(position, facing, remaining_trees, not has_stone).items():
            if goal.startswith('forge'):
                if max(abs(end[0] - table[0]), abs(end[1] - table[1])) > 1:
                    continue
                tail = 0 if goal == 'forge_stone' else remaining(end, heading, wood - 1, True, False, remaining_trees)
            else:
                target = add(end, DIRS[heading])
                if target not in targets:
                    continue
                if goal == 'tree':
                    tail = remaining(end, heading, wood + 1, pickaxe, has_stone, remaining_trees - {target})
                else:
                    tail = remaining(end, heading, wood, pickaxe, True, remaining_trees)
            best = min(best, cost + 1 + tail)
        return best

    cost = remaining((0, 0), row['facing'], row['start'][0], False, False, trees)
    return int(cost) if cost < float('inf') else None


def run():
    rows = p.read_pin(synthetic.MANIFEST)['rows']
    totals = {kind: Counter() for kind in p.STRATA}
    for row in rows:
        if row['role'] == p.COMPOSITION:
            costs = (optimal_steps(row, 2), optimal_steps(row, 1))
            totals[row['kind']][costs] += 1
    return dict(schema='crafter_development_v3_offline_geometry_v1', manifest=synthetic.MANIFEST,
                rows={kind: [dict(B=b, C=c, scenes=n) for (b, c), n in table.items()]
                      for kind, table in totals.items()}, horizon=24, request_cap=12,
                oracle_layout_access=True, policy_input=False, native_constructs=0, native_steps=0)


if __name__ == '__main__':
    import os

    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'offline diagnostic hides CUDA')
    target = synthetic.ROOT.parent / 'development-v3-cpu-handoff-geometry-v1.json'
    synthetic.files.commit(target, run())
