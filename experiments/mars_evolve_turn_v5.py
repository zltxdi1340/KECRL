"""Direction-normalized sensor for the extra bypass diagnostic only."""

from pathlib import Path
import sys
from experiments import mars_evolve_bypass_v5 as probe
from experiments.mars_evolve_v5 import TILES, policy_state, tile


def forward_state(rgb, inv, refs):
    env = forward_state.env
    player = env._player
    facing = tuple(player.facing)
    assert facing in ((0, 1), (0, -1))
    aligned = rgb.copy()
    if facing == (0, -1):
        aligned[35:42, 28:35] = rgb[21:28, 28:35]
    # Check after reading pixels. Native state is only an invariant, never a feature.
    value = policy_state(aligned, inv, refs)
    assert TILES[tile(aligned, refs)] == env._world[player.pos + player.facing][0]
    return value


def main(*args):
    native = probe.create

    def create(*a):
        env = native(*a)
        forward_state.env = env
        return env

    probe.create = create
    probe.policy_state = forward_state
    try:
        probe.main(*args)
    finally:
        probe.create = native
        probe.policy_state = policy_state


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(*map(Path, sys.argv[1:]))
