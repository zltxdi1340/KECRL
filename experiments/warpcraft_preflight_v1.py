"""Small headless CPU test with two independent instances and inert controls."""

import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import warpcraft.api as wc


def rollout():
    voxels = np.zeros((64, 64, 32), dtype=np.uint8)
    voxels[:, :, 0] = wc.BLOCK_STONE
    voxels[38, 25:41, 1:5] = wc.BLOCK_STONE
    env = wc.create_world(
        source_world=wc.SourceWorld(voxels=voxels),
        world_shape=voxels.shape,
        num_worlds=8,
        exec_mode=0,
        movement=wc.MovementConfig(swept_collision=True),
    )
    wc.install_topology(
        env,
        wc.periodic_portals(x_min=1, x_max=63, y_min=1, y_max=63, z_min=1, z_max=30),
    )
    rows = []
    for i in range(17):
        if i:
            env.episode.action.zero_()
            env.episode.action[:4, wc.ActionChannel.LOCOMOTION] = (
                wc.LocomotionAction.FORWARD
            )
            env.step()
        env.render()
        rgb = env.frame.rgba.numpy()
        dep = env.frame.depth.numpy()
        assert rgb.shape == (8, 32, 32, 4) and dep.shape == (8, 32, 32, 1)
        # MISS_DEPTH is +inf in the upstream ray tracer.
        assert (dep >= 0).all() and np.isfinite(dep).any(axis=(1, 2, 3)).all()
        rows.append(
            dict(
                pos=env.player.pos.tolist(),
                frames=[hashlib.sha256(x.tobytes()).hexdigest() for x in rgb],
                depth=hashlib.sha256(dep.tobytes()).hexdigest(),
            )
        )
    return rows


if __name__ == "__main__":
    a, b = rollout(), rollout()
    dx = np.array(a[-1]["pos"]) - a[0]["pos"]
    out = dict(
        python=platform.python_version(),
        replay=a == b,
        displacement=dx.tolist(),
        steps=2 * 8 * 16,
        trials=[a, b],
    )
    Path(sys.argv[1]).open("x").write(json.dumps(out))
    print(out["replay"], dx)
