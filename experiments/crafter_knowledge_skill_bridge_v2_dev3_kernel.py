"""Development-v3 public encoder, fixed adaptation and independent replay scope."""
from contextlib import contextmanager

from experiments import crafter_knowledge_skill_bridge_v2_dev2_entry as dev2
from experiments import crafter_knowledge_skill_bridge_v2_dev2_execution as execution
from experiments import crafter_knowledge_skill_bridge_v2_dev2_audit as audit

p, e = dev2.p, dev2.e
public = e.public
DIRS = public.p.DIRS
FEATURES = 182
ADAPT_LR = 0.010
PRIOR_LR = 0.016
TRANSFER_LR = 0.008
BasePolicy = e.FrozenPolicy


def orient_grid(grid, goal, heading):
    material = e.MATERIAL.get(goal, 'table')
    # Choose a canonical view of the same public target. Rotation only relabels
    # the coordinate basis and four movement actions; no path is computed.
    choices = []
    for turn in range(4):
        rotated = {p.rotate(*point, turn): name for point, name in grid.items()}
        target = public.nearest(rotated, material)
        if target is None:
            return grid, heading, 0
        x, y = target
        key = (-x, y)
        choices.append((key, turn, rotated))
    _, turn, rotated = min(choices, key=lambda row: (row[0], row[1]))
    facing = DIRS.index(p.rotate(*DIRS[heading], turn)) if heading >= 0 else -1
    return rotated, facing, turn


class FeatureVector(list):
    def __init__(self, values, turn):
        super().__init__(values)
        self.turn = turn


class FrozenPolicy(BasePolicy):
    def act(self, vector):
        action = super().act(vector)
        return DIRS.index(p.rotate(*DIRS[action], (-vector.turn) % 4)) if action < 4 else action


def relative(grid, material, heading):
    target = public.nearest(grid, material) if material is not None else None
    if target is None:
        return [0.0] * 36
    x, y = target

    # Only look at four tiles in the current public frame. These are geometric
    # descriptors, including for unavailable neighbors, with no route labels.
    neighbor_distance = [(abs(x - dx) + abs(y - dy)) / 7
                         if grid.get((dx, dy)) in ('sand', 'grass') else 1.0 for dx, dy in DIRS]
    neighbor_offset = [max(abs(x - dx), abs(y - dy)) / 5
                       if grid.get((dx, dy)) in ('sand', 'grass') else 1.0 for dx, dy in DIRS]
    return [1.0, x / 4, y / 3, abs(x) / 4, abs(y) / 3,
            float(abs(x) + abs(y) == 1), float(max(abs(x), abs(y)) <= 1),
            *(float(x * dx + y * dy > 0) for dx, dy in DIRS),
            *(float(grid.get((dx, dy)) == material) for dx, dy in DIRS),
            float(heading >= 0 and grid.get(DIRS[heading]) == material),
            *(float(grid.get((x + dx, y + dy)) in ('sand', 'grass')) for dx, dy in DIRS),
            *(float(x * dx + y * dy > 0 and grid.get((dx, dy)) in ('sand', 'grass')) for dx, dy in DIRS),
            *(float(x * dx + y * dy > 0 and grid.get((dx, dy)) in ('table', 'tree', 'stone', 'water'))
              for dx, dy in DIRS), *neighbor_distance, *neighbor_offset]


def features(snapshot, goal):
    """Encode RGB-derived tiles, public inventory and directional action history."""
    grid, heading, turn = orient_grid(e.tiles(snapshot), goal, snapshot['heading'])
    stock = snapshot['inventory']
    target = e.MATERIAL.get(goal)
    # A receives the same local evidence channels without a prescribed subgoal.
    # Wood collection has the same action contract with either downstream stock.
    inventory = [0.0] * 4 if goal == 'wood' else [min(stock[key], 2) / 2 for key in e.ITEMS[:4]]
    if target is not None:
        # Explicit request geometry occupies the same channels for tree/stone/table.
        context = [0.0] * 108
    else:
        context = [value for material in ('tree', 'stone', 'table') for value in relative(grid, material, heading)]
    vector = [*context, *relative(grid, target, heading), *inventory,
              *(float(goal == value) for value in public.p.GOALS),
              *(float(heading == value) for value in range(-1, 4)),
              *(float(grid.get((dx, dy)) in ('sand', 'grass')) for dx, dy in DIRS),
              *(float(grid.get((dx, dy)) == 'water') for dx, dy in DIRS),
              *(float(grid.get((dx, dy)) is None) for dx, dy in DIRS),
              *(float(grid.get((dx, dy)) == 'table') for dx, dy in DIRS),
              *(float(grid.get((dx, dy)) == 'tree') for dx, dy in DIRS),
              float(stock['wood'] > 0 and stock['wood_pickaxe'] > 0 and stock['stone'] > 0),
              float(stock['wood_pickaxe'] > 0 and stock['stone'] > 0),
              float(stock['wood'] > 0 and public.near_table(grid)),
              float(stock['wood'] > 0 and stock['stone'] > 0 and public.near_table(grid))]
    if goal == 'wood':
        vector[-4:] = [0.0] * 4
    p.require(len(vector) == FEATURES, 'development-v3 feature dimensionality')
    return FeatureVector(vector, turn)


def model(device):
    import torch

    return torch.nn.Sequential(torch.nn.Linear(FEATURES, 64), torch.nn.Tanh(),
                               torch.nn.Linear(64, len(e.ACTIONS))).to(device)


def fit(samples, seed, budget, device, *, steps=48, prior=None, pooled=False):
    import torch

    p.require(samples and steps == (64 if pooled else 48), 'fixed optimizer allocation')
    torch.manual_seed(seed)
    network = model(device)
    if prior is not None:
        network.load_state_dict(prior.model.state_dict())
    rate = PRIOR_LR if pooled else TRANSFER_LR if prior is not None else ADAPT_LR
    x = torch.tensor([vector for vector, _ in samples], dtype=torch.float32, device=device)
    rotated_labels = [DIRS.index(p.rotate(*DIRS[label], vector.turn)) if label < 4 else label
                      for vector, label in samples]
    y = torch.tensor(rotated_labels, dtype=torch.long, device=device)
    optimizer = torch.optim.Adam(network.parameters(), lr=rate, fused=False)

    def update():
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(network(x), y)
        p.require(bool(torch.isfinite(loss)), 'nonfinite optimizer loss')
        loss.backward()
        optimizer.step()

    for _ in range(steps):
        budget.call(p.SUPPORT, 'prior_update' if pooled else 'update', str(seed), update)
    return e.FrozenPolicy(e.freeze(network), device)


def check_first(episode, first):
    p.require(episode.row['scene_id'] in first, 'sealed development-only first frame registry')
    p.require(episode.state['rgb_sha256'] == first[episode.row['scene_id']],
              'development-v3 first frame mismatch before action')


def start_case(row, budget, factory, ground, actors, limit):
    episode = execution.Episode.open(row, budget, factory, ground, limit)
    actor = actors.get(row['upstream'])
    # The downstream command requires at least one native step. Give the real
    # upstream Module the rest of the same horizon and use the actual remainder.
    prefix = (execution.travel(episode, row['upstream'], actor, limit - 1, prefix=True)
              if actor is not None else None)
    return episode, prefix


@contextmanager
def scope(first=None):
    base = execution.Episode

    class Episode(base):
        @classmethod
        def open(cls, row, budget, factory, ground, limit):
            if first is not None:
                p.require(row['scene_id'] in first, 'sealed development-only first frame registry')
            episode = super().open(row, budget, factory, ground, limit)
            if first is not None:
                check_first(episode, first)
            return episode

    with dev2.kernel_scope(Episode), dev2.override(e, {'features': features, 'fit': fit, 'FrozenPolicy': FrozenPolicy}), \
         dev2.override(public, {'new_model': model}), dev2.override(execution, {'start_case': start_case}):
        yield


def assess(units, manifest, views, load_weight, ground, first):
    for unit in units:
        captures = (unit['terminal'], *unit['support'].values(), *unit['retention'].values(),
                    *(receipt['trials'] for receipt in unit['qualifications'].values()))
        p.require(all(case['observations'][0]['rgb_sha256'] == first.get(case['scene_id'])
                      for group in captures for case in group), 'independent first-frame readback differs from the pin')
    report = audit.audit_development(units, manifest, views, load_weight, ground)
    gate = report['gate']
    totals = {arm: sum(gate['counts'][arm].values()) for arm in p.ARMS}
    slots = {}
    for unit in units:
        expected = ('chain',) if unit['arm'] == 'A' else p.SLOTS
        slots[f"{unit['root']}/{unit['arm']}"] = {
            slot: unit['qualifications'].get(slot, {}).get('assessment') for slot in expected}
    passed = all(record and record['status'] == 'passed' and record['successes'] >= 44
                 and record['valid'] == 48 and record['hard_violations'] == 0
                 and record['headings'] == [0, 1, 2, 3]
                 for key, group in slots.items() if not key.endswith('/A') for record in group.values())
    windows = 80 <= totals['C'] <= 86 and 92 <= totals['D'] <= 96
    report['gate'] = dict(gate, totals=totals, slots=slots, slot_qualification_passed=bool(passed),
                          success_windows_passed=windows, passed=bool(gate['passed'] and passed and windows))
    return report
