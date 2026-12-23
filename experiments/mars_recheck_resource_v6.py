"""Native post-hoc test of a resource conflict. No recipe table enters selection."""

import sys, time, json
from pathlib import Path
from hashlib import sha256
import torch
from experiments.mars_evolve_v5 import (
    WORLD,
    create,
    atlas,
    run,
    setup,
    install,
    step,
    chooser,
    policy_state,
    OPTIONS,
    dump,
)
from experiments.mars_evolve_analysis_v5 import read

KEYS = ("wood", "stone", "wood_pickaxe", "stone_pickaxe", "sapling", "diamond")


def trial(env, refs, q, seed, task, count, mode):
    sign = 1 if seed % 2 else -1
    target = (2 * sign, 0)
    install(
        env,
        seed,
        {
            target: ("sand", "diamond")[task],
            (-sign, 1): "table",
            (-sign, -1): "furnace",
            (0, -2): "stone",
        },
    )
    env._player.inventory.update(wood=int(mode == "given"), stone=count)
    inv = env._player.inventory.copy()
    rgb = env._obs()
    rec = dict(
        seed=seed,
        initial=sha256(rgb.tobytes()).hexdigest(),
        actions=[],
        stocks=[],
        start=[int(inv[k]) for k in KEYS],
        success=False,
    )

    def act(a):
        nonlocal rgb, inv
        assert len(rec["actions"]) < 9
        rgb, inv = step(env, a)
        rec["actions"].append(a)
        rec["stocks"].append([int(inv[k]) for k in KEYS])

    if mode == "old":
        act("move_up")
        act("do")
        act("move_down")
    elif mode == "new":
        for _ in range(4):
            act(OPTIONS[chooser(q, policy_state(rgb, inv, refs))])
            if inv["wood"]:
                break
    else:
        assert mode == "given"
    assert tuple(env._player.pos) == (12, 12)
    rec["prefix"] = len(rec["actions"])
    if inv["wood"]:
        act(("make_wood_pickaxe", "make_stone_pickaxe")[task])
        if inv[KEYS[2 + task]]:
            act("move_right" if sign == 1 else "move_left")
            assert tuple(env._player.pos + env._player.facing) == (12 + target[0], 12)
            act("do")
            rec["success"] = inv[KEYS[4 + task]] == 1
    return rec


def generate(dev, ck, out):
    torch.set_num_threads(1)
    start = time.monotonic()
    out.mkdir()
    env = create(out, WORLD)
    refs = atlas()
    for k, d in read(dev / "train.json").items():
        base = 950000000 + 100000 * (int(k) - 5111)
        file = ck / f"{k}-64.json"
        assert sha256(file.read_bytes()).hexdigest() == d["saves"]["64"]
        q = read(file)
        qual = []
        for j in range(32):
            item = setup(base + j, j, "no_source")
            item["reserve"] = 2
            qual.append(run(env, refs, item, "check", q=q))
        cells = []
        for i in range(4):
            task, n = i // 2, 1 + i % 2
            seed = base + 1000 + i * 1000
            cells.append(
                dict(
                    given=[
                        trial(env, refs, q, seed + j, task, n, "given")
                        for j in range(4)
                    ],
                    history=[
                        trial(env, refs, q, seed + 100 + j, task, n, "old")
                        for j in range(8)
                    ],
                    probes=[
                        trial(env, refs, q, seed + 200 + j, task, n, "new")
                        for j in range(4)
                    ],
                    final=[
                        {
                            m: trial(env, refs, q, seed + 300 + j, task, n, m)
                            for m in ("old", "new")
                        }
                        for j in range(24)
                    ],
                )
            )
        dump(out / f"{k}.json", dict(qualification=qual, cells=cells))
        print(k, flush=True)
    dump(
        out / "runtime.json",
        dict(
            seconds=time.monotonic() - start,
            device="cpu",
            torch=torch.__version__,
            python=sys.version,
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    generate(*map(Path, sys.argv[1:]))
