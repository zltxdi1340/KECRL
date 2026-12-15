"""CPU-only supervision for movements after clearing a public table obstruction."""
from contextlib import contextmanager

from experiments import crafter_knowledge_skill_bridge_v2_dev3_handoff_v1 as handoff

base, p, e, public, DIRS = handoff.base, handoff.p, handoff.e, handoff.public, handoff.DIRS
PROFILES = {
    'detour-sequence': (0.018, 0.018, 0.010),
    'detour-sequence-low-rate': (0.011, 0.018, 0.007),
    'detour-sequence-context': (0.016, 0.020, 0.009),
}
HORIZON = 7
SAMPLE_CAP = 40


def projected_view(source, position):
    x, y = position
    return {(a - x, b - y): material for (a, b), material in source.items()
            if (a, b) != position and not handoff.outside((a - x, b - y), 0)}


def table_obstructs(view):
    target = public.nearest(view, 'tree')
    if target is None:
        return False
    tx, ty = target
    return any(view.get((dx, dy)) == 'table' and
               ((tx == dx == 0 and ty * dy > 1) or (ty == dy == 0 and tx * dx > 1))
               for dx, dy in DIRS)


def support_detour_sequences(snapshot):
    """Return complete labelled detours inside the observed support-frame overlap."""
    source = e.tiles(snapshot)
    inventory = snapshot['inventory']
    observation = public.Public(None, inventory)
    sequences = []
    for initial, material in sorted(source.items()):
        if material not in ('grass', 'sand') or sum(map(abs, initial)) > 4:
            continue
        if not table_obstructs(projected_view(source, initial)):
            continue
        # A table-side start has a directional history even when wood is absent.
        for initial_heading in range(4):
            position, heading = initial, initial_heading
            sequence, visited = [], set()
            for _ in range(HORIZON):
                if (position, heading) in visited:
                    break
                visited.add((position, heading))
                grid = projected_view(source, position)
                action = handoff.BASE_TEACHER(observation, grid, 'wood', heading)
                if action is None:
                    break
                state = dict(inventory=inventory, heading=heading,
                             tiles=[[*point, tile] for point, tile in sorted(grid.items())])
                sequence.append((state, action))
                if action == 4:
                    sequences.append(sequence)
                    break
                dx, dy = DIRS[action]
                destination = position[0] + dx, position[1] + dy
                if source.get(destination) in ('sand', 'grass'):
                    position = destination
                heading = action
    return sequences


def detour_features(snapshot, goal, context):
    vector = handoff.encoded(snapshot, goal, priority=True, local='stone')
    if not context or goal != 'wood':
        return vector
    grid, facing, turn = base.orient_grid(e.tiles(snapshot), goal, snapshot['heading'])
    target = public.nearest(grid, 'tree')
    if target is None:
        return vector
    for i, offset in enumerate(DIRS):
        dx, dy = offset
        vector[i] = float(facing == i)
        vector[4 + i] = float(grid.get(offset) in ('sand', 'grass'))
        vector[8 + i] = float(grid.get(offset) == 'table')
        vector[12 + i] = float(not handoff.outside((target[0] - dx, target[1] - dy), turn))
        vector[16 + i] = float(grid.get(offset) in ('sand', 'grass') and
                               abs(target[0] - dx) + abs(target[1] - dy) < sum(map(abs, target)))
    return vector


@contextmanager
def scope(first, profile, *, support=False):
    rates = dict(zip(('ADAPT_LR', 'PRIOR_LR', 'TRANSFER_LR'), PROFILES[profile], strict=True))
    original_demo = base.execution.demonstration

    def features(snapshot, goal):
        return detour_features(snapshot, goal, profile == 'detour-sequence-context')

    def demonstration(episode, goal, *, support_labels):
        start = len(episode.steps)
        result, samples, captures = original_demo(episode, goal, support_labels=support_labels)
        if goal != 'wood' or result != 'success' or not support_labels:
            return result, samples, captures
        p.require(support and episode.row['role'] == p.SUPPORT, 'detour labels restricted to support')
        visible_sequences = [sequence for state in episode.observations[start:-1]
                             for sequence in support_detour_sequences(state)]
        # Keep complete detour state sets. In particular, do not truncate every
        # example immediately after the first sidestep.
        candidates = {}
        for sequence in visible_sequences:
            unique = {}
            for state, action in sequence:
                vector = features(state, 'wood')
                canonical_action = DIRS.index(p.rotate(*DIRS[action], vector.turn)) if action < 4 else action
                unique.setdefault((tuple(vector), canonical_action), (vector, action))
            if len(candidates.keys() | unique.keys()) <= SAMPLE_CAP:
                candidates.update(unique)
        augmented = list(candidates.values())
        return result, samples * max(1, len(augmented) // len(samples)) + augmented, captures

    with handoff.scope(first, 'occluded-support', support=support), base.dev2.override(base, rates), \
         base.dev2.override(e, {'features': features}), \
         base.dev2.override(base.execution, {'demonstration': demonstration}):
        yield
