"""Serial only. Each episode installer owns private state until the first frame."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import mars
from mars import constants, objects

WORLDS = ("default", "world_npc_ach", "world_terr_ach", "world_terr_npc_ach")
TESTS = (
    ("diamond", "iron_pickaxe"),
    ("coal", None),
    ("iron", None),
    ("sand", "wood_pickaxe"),
)
SOURCE = Path(mars.__file__).resolve().parents[1] / "final_world"


def build(name, directory, seed):
    folder = directory / name
    folder.mkdir(exist_ok=True)
    config = folder / "world.yaml"
    original = SOURCE / name / "world.yaml"
    if not config.exists():
        shutil.copyfile(original, config)
    assert config.read_bytes() == original.read_bytes()
    constants.read_world(config)
    return mars.Env(
        area=(24, 24),
        size=(63, 63),
        reward=False,
        length=16,
        seed=seed,
        args=SimpleNamespace(gen_world=False, load_world=folder),
    )


def install(env, seed, tiles, tool=None):
    w = env._world
    w.reset(seed=seed)
    env._step = 0
    env._update_time()
    for x in range(5, 20):
        for y in range(5, 20):
            w[x, y] = tiles.get((x - 12, y - 12), "grass")
    p = objects.Player(w, (12, 12))
    if tool:
        p.inventory[tool] = 1
    w.add(p)
    env._player, env._last_health = p, p.health
    env._unlocked, env.all_reward, env.score_tracker = set(), 0, 0
    env.success_rate = dict.fromkeys(p.achievements, 0)
    return env._obs(), p.inventory.copy()


def step(env, action):
    frame, reward, done, info = env.step(env.action_names.index(action))
    assert reward == 0 and not done
    return frame, info["inventory"].copy()


def assay(env, seed, test):
    tile, tool = TESTS[test]
    frame, start = install(env, seed, {(0, 1): tile}, tool)
    _, end = step(env, "do")
    return {k: end[k] - v for k, v in start.items() if end[k] != v}


def native(env):
    h = sha256(env.reset().tobytes())
    for a in ("noop", "move_left", "do", "move_right", "move_down", "do"):
        obs, inv = step(env, a)
        h.update(obs.tobytes())
        h.update(json.dumps(inv, sort_keys=True).encode())
    return h.hexdigest()


if __name__ == "__main__":
    target = Path(sys.argv[1])
    target.mkdir()
    worlds = sorted(p.name for p in SOURCE.iterdir() if (p / "world.yaml").is_file())
    rows = {}
    for i, name in enumerate(worlds + worlds[::-1]):
        game = build(name, target, 210021)
        row = dict(
            native=native(game),
            config=sha256((target / name / "world.yaml").read_bytes()).hexdigest(),
            probes=[
                [assay(game, 210030 + 4 * j + k, k) for k in range(4)] for j in range(4)
            ],
        )
        print(name, row["probes"][0], flush=True)
        rows.setdefault(name, []).append(row)
    (target / "records.json").write_text(json.dumps(rows, indent=2))
    assert len(rows) == 8 and all(a == b for a, b in rows.values())
