"""Post-run integrity check. Replay recorded actions in fresh worlds, without a policy."""

import json
from pathlib import Path
import random
import sys
import numpy as np
from experiments.mars_open_v17 import seeds, LIMIT, ARMS
from src.environments.mars_open_v17 import OpenMars


def replay(root, out, index):
    assert __debug__
    seed, _ = seeds(index)
    dest = out / str(index)
    dest.mkdir()
    for arm in ARMS:
        data = json.loads((root / str(index) / arm / "life.json").read_text())
        random.seed(seed)
        np.random.seed(seed)
        env = OpenMars(dest / arm, seed, LIMIT, arm != "native")
        assert env.initial == data["map_sha"] and env.observation() == data["initial"]
        for row in data["records"]:
            for event in row["events"]:
                after = env.act(event["action"])
                assert after == event["after"], (index, arm, env.steps)
        assert env.done and env.steps == data["steps"]
        print("MATCH", index, arm, env.steps, flush=True)


if __name__ == "__main__":
    replay(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
