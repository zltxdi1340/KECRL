"""Paired development replication, with a stable NPC draw order in all arms."""

import sys
from pathlib import Path
from contextlib import contextmanager
from src.environments import mars_open_v17
from src.environments.mars_open_v17b import StableOpenMars
from experiments import mars_open_v17 as runner, replay_mars_open_v17 as replay


@contextmanager
def stable_world():
    # v17 imports its adapter inside run(); the replay imports at module load.
    # Scope this binding to the isolated CLI process. Preserve both frozen files.
    old_runner, old_replay = mars_open_v17.OpenMars, replay.OpenMars
    try:
        mars_open_v17.OpenMars = replay.OpenMars = StableOpenMars
        yield
    finally:
        mars_open_v17.OpenMars, replay.OpenMars = old_runner, old_replay


if __name__ == "__main__":
    mode, root, i = sys.argv[1:]
    root = Path(root)
    with stable_world():
        if mode == "run":
            runner.run(root / "run", int(i))
        elif mode == "replay":
            replay.replay(root / "run", root / "replay", int(i))
        else:
            raise ValueError(mode)
