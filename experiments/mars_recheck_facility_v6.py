"""A non-consumed precondition diagnostic. Native movement, crafting and contact."""

from pathlib import Path
import random, sys, time
from hashlib import sha256
import torch
from experiments.mars_evolve_v5 import (
    WORLD,
    create,
    atlas,
    install,
    step,
    OPTIONS,
    policy_state,
    chooser,
    dump,
)
from experiments.mars_evolve_analysis_v5 import read
from experiments.mars_recheck_resource_v6 import KEYS


def play(env, refs, q, seed, t, mask, mode, mirror):
    side = -1 if mirror else 1
    target = (0, -3)
    tiles = {
        (side, -1 if mask & 1 else 1): "table",
        (-side, -1 if mask & 2 else 1): "furnace",
        (0, 1): "stone",
        target: ("sand", "diamond")[t],
    }
    install(env, seed, tiles)
    env._player.inventory.update(
        wood=int(mode in ("test", "start")), stone=1 if mode in ("test", "start") else 2
    )
    rgb = env._obs()
    inv = env._player.inventory.copy()
    rec = dict(
        actions=[],
        stocks=[],
        initial=sha256(rgb.tobytes()).hexdigest(),
        success=False,
        craft=None,
        location=None,
    )

    def act(action):
        nonlocal rgb, inv
        assert len(rec["actions"]) < 8
        rgb, inv = step(env, action)
        rec["actions"].append(action)
        rec["stocks"].append([int(inv[k]) for k in KEYS])

    if mode in ("old", "rescue"):
        act("do")
    if mode == "test" or mode == "new" or (mode == "rescue" and not inv["wood"]):
        act("move_up")
        if mode != "test":
            for _ in range(4 if mode == "new" else 2):
                aligned = rgb.copy()
                aligned[35:42, 28:35] = rgb[21:28, 28:35]
                act(OPTIONS[chooser(q, policy_state(aligned, inv, refs))])
                if inv["wood"]:
                    break
    if not inv["wood"]:
        return rec
    y = int(env._player.pos[1]) - 12
    assert y in (-1, 0) and inv["stone"] >= 1
    near, _ = env._world.nearby(env._player.pos, 1)
    visible = int("table" in near) + 2 * int("furnace" in near)
    assert visible == (mask if y else 3)
    rec["location"] = visible
    act(("make_wood_pickaxe", "make_stone_pickaxe")[t])
    rec["craft"] = bool(inv[KEYS[2 + t]])
    if mode in ("test", "start") or not rec["craft"]:
        return rec
    for _ in range(2 + y):
        act("move_up")
    assert tuple(env._player.pos + env._player.facing) == (12, 9)
    act("do")
    rec["success"] = bool(inv[KEYS[4 + t]])
    return rec


def generate(base, ck, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    out.mkdir()
    env = create(out, WORLD)
    refs = atlas()
    for k, d in read(base / "dev/train.json").items():
        file = ck / f"{k}-64.json"
        assert sha256(file.read_bytes()).hexdigest() == d["saves"]["64"]
        assert (
            sum(
                row["reason"] == "wood"
                for row in read(base / "resource" / f"{k}.json")["qualification"]
            )
            >= 16
        )
        q = read(file)
        seed = 970000000 + (int(k) - 5111) * 100000
        rng = random.Random(seed + 50000)
        probes = []
        rows = []
        for t in range(2):
            probes.append(
                [
                    play(
                        env,
                        refs,
                        q,
                        seed + t * 10 + i,
                        t,
                        i % 4,
                        "test" if i < 4 else "start",
                        False,
                    )
                    for i in range(5)
                ]
            )
        for j in range(16):
            cases = [(task, mask) for task in range(2) for mask in range(4)]
            rng.shuffle(cases)
            for task, mask in cases:
                n = seed + 1000 + len(rows)
                records = {
                    m: play(env, refs, q, n, task, mask, m, True)
                    for m in ("old", "new", "rescue")
                }
                assert len({r["initial"] for r in records.values()}) == 1
                rows.append(dict(task=task, mask=mask, seed=n, records=records))
        dump(out / f"{k}.json", dict(probes=probes, rows=rows))
        print(k, flush=True)
    dump(
        out / "runtime.json",
        dict(
            device="cpu",
            python=sys.version,
            torch=torch.__version__,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    generate(*map(Path, sys.argv[1:]))
