"""Narrow, support-trained wood features for the SSD synthetic calibration."""
from pathlib import Path

from experiments import crafter_knowledge_skill_bridge_v2_dev3_refill_v1 as first

p, e, kernel = first.p, first.e, first.kernel
PROFILE = 'public-wood-far-target-v2'
OUTPUT = first.OUTPUT.with_name('development-v3-cpu-ssd-refill-v2')


def encode(snapshot, goal):
    vector = first.detour.detour_features(snapshot, goal, context=False)
    if goal != 'wood':
        return vector
    grid, heading, turn = kernel.orient_grid(e.tiles(snapshot), goal, snapshot['heading'])
    target = first.handoff.public.nearest(grid, 'tree')
    if target is not None and sum(map(abs, target)) >= 3:
        # At longer range, describe the visible continuation cell per action.
        # Unknown and blocked cells remain distinct from visible traversable cells.
        for index, (dx, dy) in enumerate(kernel.DIRS):
            adjacent = grid.get((dx, dy))
            ahead = grid.get((2 * dx, 2 * dy))
            vector[index] = float(adjacent in ('grass', 'sand'))
            vector[4 + index] = float(ahead in ('grass', 'sand'))
            vector[8 + index] = float(adjacent is None or ahead is None)
            vector[12 + index] = float(not first.handoff.outside((target[0] - dx, target[1] - dy), turn))
            vector[16 + index] = float(dx * target[0] + dy * target[1] > 0)
    return vector


def install():
    first.CANDIDATE = PROFILE
    first.OUTPUT = OUTPUT
    first.encode = encode
    first.install()


if __name__ in ('__main__', '__mp_main__'):
    install()
if __name__ == '__main__':
    first.files.commit(OUTPUT.with_name(OUTPUT.name + '-variant.json'),
                       dict(source=first.files.entry.pin(Path(__file__)),
                            shared_clock_sha256=first.CLOCK_SHA,
                            changes='far-tree local continuation features only',
                            formal_authorized=False))
    first.main()
