"""CPU development calibration of public stone-to-wood handoff geometry."""
from collections import deque
from contextlib import contextmanager

import torch

from experiments import crafter_knowledge_skill_bridge_v2_dev3_kernel as base

p, e = base.p, base.e
public = base.public
DIRS = base.DIRS
BASE_TEACHER = public.teacher
PROFILES = {
    'contact': (0.010, 0.016, 0.008, False, False, False),
    'contact-priority': (0.014, 0.018, 0.010, True, False, False),
    'local-score': (0.014, 0.018, 0.010, True, True, False),
    'support-translation': (0.018, 0.018, 0.010, True, True, True),
    'occluded-support': (0.018, 0.018, 0.010, True, 'stone', 'occluded'),
}
LOCAL_WIDTH = 13
LOCAL_FEATURES = base.FEATURES + 1 + 5 * LOCAL_WIDTH


def outside(point, turn):
    width, height = (3, 4) if turn % 2 else (4, 3)
    return abs(point[0]) > width or abs(point[1]) > height


def approaches(grid, *, turn=0):
    """Known stone contacts that preserve at least one currently visible tree."""
    known_trees = [xy for xy, material in grid.items() if material == 'tree']
    candidates = []
    for (x, y), material in grid.items():
        if material != 'stone':
            continue
        for direction, (dx, dy) in enumerate(DIRS):
            stand = (x - dx, y - dy)
            if stand != (0, 0) and grid.get(stand) not in ('sand', 'grass'):
                continue
            clearance = sum(not outside((tx - stand[0], ty - stand[1]), turn) for tx, ty in known_trees)
            if clearance:
                candidates.append((stand, direction, clearance))
    return sorted(candidates, key=lambda row: (sum(abs(a) for a in row[0]), -row[2], row[0], row[1]))


def support_teacher(observation, grid, goal, heading):
    if goal != 'stone' or observation.inv['wood']:
        return BASE_TEACHER(observation, grid, goal, heading)
    oriented, facing, turn = base.orient_grid(grid, goal, heading)
    goals = approaches(oriented, turn=turn)
    for stand, direction, _ in goals:
        first = first_support_action(oriented, stand, direction, facing)
        if first is not None:
            return DIRS.index(p.rotate(*DIRS[first], (-turn) % 4)) if first < 4 else first
    return BASE_TEACHER(observation, grid, goal, heading)


def first_support_action(grid, stand, direction, facing):
    """Public BFS restricted to support supervision. Return a first label only."""
    queue = deque([((0, 0), None)])
    visited = {(0, 0)}
    while queue:
        position, first = queue.popleft()
        if position == stand:
            return first if first is not None else (4 if direction == facing else direction)
        for action, (dx, dy) in enumerate(DIRS):
            neighbor = (position[0] + dx, position[1] + dy)
            if neighbor not in visited and grid.get(neighbor) in ('sand', 'grass'):
                visited.add(neighbor)
                queue.append((neighbor, action if first is None else first))
    return None


def encoded(snapshot, goal, *, priority, local=False):
    vector = base.features(snapshot, goal)
    grid, facing, turn = base.orient_grid(e.tiles(snapshot), goal, snapshot['heading'])
    safe = approaches(grid, turn=turn) if goal == 'stone' and not snapshot['inventory']['wood'] else []
    if safe:
        stand, direction, clearance = safe[0]
        # Geometric descriptors only. Action choice remains the frozen argmax.
        contact_grid = dict(grid)
        contact_grid[stand] = 'contact'
        contact = base.relative(contact_grid, 'contact', facing)
        vector[:36] = contact
        vector[36:42] = [1., float(stand == (0, 0) and direction == facing),
                         *(float(d == direction) for d in range(4))]
        vector[42:44] = [len(safe) / 4, clearance / 4]
        if priority:
            vector[72:108] = vector[108:144]
            vector[108:144] = contact
    if local:
        gather = goal in ('wood', 'stone') if local is True else goal == local
        vector.append(float(gather))
        if gather:
            vector.extend(action_geometry(grid, facing, e.MATERIAL[goal], safe))
        else:
            vector.extend([0.] * (5 * LOCAL_WIDTH))
    return vector


def action_geometry(grid, facing, material, safe):
    """Observable attributes of each immediate action, without a route or action label."""
    target = public.nearest(grid, material)
    if target is None:
        return [0.] * (5 * LOCAL_WIDTH)
    stand = safe[0][0] if safe else None
    walkable = ('sand', 'grass')

    def distance(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    values = []
    for action in range(5):
        active = action != 4
        bearing = action if active else facing
        offset = DIRS[bearing] if bearing >= 0 else (0, 0)
        tile = grid.get(offset)
        advance = active and tile in walkable
        next_position = offset if advance else (0, 0)
        next_distance = distance(next_position, target)
        align = tile == material
        contact = stand == (0, 0) and safe[0][1] == bearing if safe else False
        values.extend([float(active), float(advance), float(active and tile in ('table', 'tree', 'stone', 'water')),
                       float(align), float(align and facing == bearing), float(contact),
                       float(stand is not None), (distance(next_position, stand) / 8 if stand is not None else 0.),
                       next_distance / 8, float(next_distance == 1),
                       (distance((0, 0), target) - next_distance),
                       float(stand is not None and distance(next_position, stand) < distance((0, 0), stand)),
                       float((not active) and align)])
    return values


class LocalScorer(torch.nn.Module):
    """Share learned directional scores across all gathering action candidates."""
    def __init__(self):
        super().__init__()
        self.main = torch.nn.Sequential(torch.nn.Linear(base.FEATURES, 64), torch.nn.Tanh(),
                                        torch.nn.Linear(64, len(e.ACTIONS)))
        self.contact = torch.nn.Sequential(torch.nn.Linear(LOCAL_WIDTH, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))

    def forward(self, x):
        main = self.main(x[..., :base.FEATURES])
        geometry = x[..., base.FEATURES + 1:].unflatten(-1, (5, LOCAL_WIDTH))
        gather = self.contact(geometry).squeeze(-1)
        logits = torch.cat((gather, main[..., 5:]), dim=-1)
        return torch.where(x[..., base.FEATURES:base.FEATURES + 1].bool(), logits, main)


def translated_wood_examples(snapshot, known_states, encode, *, occluded_only=False):
    """Relabel overlapping public views from wood support only, without Env calls."""
    grid = e.tiles(snapshot)
    inventory = snapshot['inventory']
    observation = public.Public(None, inventory)
    examples = []
    for (x, y), tile in sorted(grid.items()):
        if tile not in ('sand', 'grass') or abs(x) + abs(y) > 4:
            continue
        overlap = {(a - x, b - y): material for (a, b), material in grid.items()
                   if (a, b) != (x, y) and not outside((a - x, b - y), 0)}
        if not any(overlap.get(offset) == 'table' for offset in DIRS):
            continue
        tree = public.nearest(overlap, 'tree')
        if tree is None:
            continue
        tx, ty = tree
        if occluded_only and not any(overlap.get((dx, dy)) == 'table' and
                (tx == 0 and dx == 0 and ty * dy > 1 or ty == 0 and dy == 0 and tx * dx > 1) for dx, dy in DIRS):
            continue
        for heading in range(4):
            key = (tuple(sorted(overlap.items())), heading)
            if key in known_states:
                continue
            action = BASE_TEACHER(observation, overlap, 'wood', heading)
            if action is not None:
                known_states.add(key)
                state = dict(inventory=inventory, heading=heading,
                             tiles=[[*point, material] for point, material in sorted(overlap.items())])
                examples.append((encode(state, 'wood'), action))
    return examples


@contextmanager
def scope(first, profile, *, support=False):
    adapt_lr, prior_lr, transfer_lr, priority, local, translations = PROFILES[profile]

    def features(snapshot, goal):
        return encoded(snapshot, goal, priority=priority, local=local)

    def model(device):
        return LocalScorer().to(device) if local else base.model(device)

    def teacher(observation, grid, goal, heading):
        if goal == 'stone':
            p.require(support, 'calibration teacher restricted to support')
        return support_teacher(observation, grid, goal, heading)

    original_demo = base.execution.demonstration

    def demonstration(episode, goal, *, support_labels):
        start = len(episode.steps)
        result, samples, captures = original_demo(episode, goal, support_labels=support_labels)
        if goal == 'wood' and result == 'success' and support_labels:
            p.require(support and episode.row['role'] == p.SUPPORT, 'support-only public translation')
            known_states = set()
            augmented = [sample for state in episode.observations[start:-1]
                         for sample in translated_wood_examples(state, known_states, features,
                            occluded_only=translations == 'occluded')]
            # Retain the real trajectory's own demonstration distribution.
            samples = samples * 4 + augmented[:min(4 * len(samples), 24)]
        return result, samples, captures

    rates = {'ADAPT_LR': adapt_lr, 'PRIOR_LR': prior_lr, 'TRANSFER_LR': transfer_lr}
    original_model = base.model
    if local:
        rates = dict(rates, model=lambda device: LocalScorer().to(device))
    with base.scope(first), base.dev2.override(e, {'features': features}), \
         base.dev2.override(base, rates), base.dev2.override(public, {
             'teacher': teacher, 'new_model': model if local else original_model}), \
         base.dev2.override(base.execution, {'demonstration': demonstration if translations else original_demo}):
        yield
