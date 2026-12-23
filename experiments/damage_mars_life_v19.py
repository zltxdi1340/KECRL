"""Post hoc observer for the final health loss. Replays only; no control inputs."""

from contextlib import contextmanager
from pathlib import Path
import random, sys, json
import numpy as np
from experiments.mars_life_v19 import seeds, ARMS, LIMIT


@contextmanager
def instrument(env, losses):
    player = env.env._player
    cls = type(player)
    descriptor = cls.health
    local = cls.__dict__.get("health")

    def write(obj, value):
        prev = descriptor.fget(obj)
        descriptor.fset(obj, value)
        if obj is player and obj.health < prev:
            frame = sys._getframe(1)
            actor = type(frame.f_locals.get("self")).__name__
            losses.append(
                dict(
                    step=env.steps + 1,
                    actor=actor,
                    operation=frame.f_code.co_name,
                    previous=int(prev),
                    health=int(obj.health),
                    sleeping=bool(obj.sleeping),
                )
            )

    try:
        cls.health = descriptor.setter(write)
        yield
    finally:
        if local is None:
            del cls.health
        else:
            cls.health = local


def run(root, i):
    from src.environments.mars_life_v19 import LifeMars

    assert __debug__
    ws, _ = seeds(i)
    dest = root / "damage" / str(i)
    dest.mkdir()
    for arm in ARMS:
        data = json.loads((root / "run" / str(i) / arm / "life.json").read_text())
        assert data["index"] == i and data["arm"] == arm and data["world_seed"] == ws
        random.seed(ws)
        np.random.seed(ws)
        env = LifeMars(dest / arm, ws, LIMIT, True)
        obs = env.observation()
        assert data["initial"] == obs and data["map_sha"] == env.initial
        losses = []
        with instrument(env, losses):
            for row in data["records"]:
                for e in row["events"]:
                    obs = env.act(e["request"])
                    assert obs == e["after"]
        assert env.done and env.steps == data["steps"]
        if obs["dead"]:
            assert losses[-1]["step"] == env.steps and losses[-1]["health"] == 0
        evidence = dict(
            losses=losses,
            terminal=losses[-1] if obs["dead"] else None,
            inventory=obs["inventory"],
        )
        with (dest / arm / "damage.json").open("x") as f:
            json.dump(evidence, f)
        print("MATCH", i, arm, env.steps, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
