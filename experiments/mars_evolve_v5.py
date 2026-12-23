"""Mars v5: endogenous resource shortfall and a tabular recovery policy."""

from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import random
import sys
import time

import numpy as np
import torch

from experiments.mars_dependency_v3 import (
    ACTIONS,
    DIRS,
    ROOTS,
    ZERO,
    add,
    create,
    dump,
    engine,
    constants,
    policies,
    sample_action,
    search,
    step,
    front,
)
from experiments.mars_preflight_v1 import install

WORLD = "world_terr_npc_ach"
OPTIONS = ("noop", "do", "place_stone", "make_wood_pickaxe")
TILES = ("grass", "sand", "table", "furnace", "tree", "stone")
SAVES = (0, 4, 16, 64)
CONDITIONS = (
    "base",
    "no_source",
    "no_furnace",
    "front_wall",
    "side_wall",
    "no_reserve",
    "neither",
    "no_source_furnace",
    "no_source_front",
)
STREAM = ("base", "front_wall", "side_wall", "no_source")


def setup(seed, index, condition):
    assert condition in CONDITIONS
    sign = 1 if index % 2 else -1
    d = 2 + index // 2 % 2
    t = -1 if index // 4 % 2 else 1
    board = [(sign * d, 0), (-sign, t), (-sign, -t)]
    trees = []
    if condition in ("front_wall", "no_source_front"):
        trees = [(sign * (d - 1), 0)]
    if condition == "side_wall":
        trees = [(sign * d, 1), (sign * d, -1)]
    return dict(
        board=board,
        trees=trees,
        seed=seed,
        case=condition,
        mine=condition
        not in ("no_source", "neither", "no_source_furnace", "no_source_front"),
        furnace=condition not in ("no_furnace", "no_source_furnace"),
        reserve=int(condition not in ("no_reserve", "neither")),
    )


def identity():
    bindings = [0, 1] * 4
    random.Random(51270).shuffle(bindings)
    ids = {}
    for r, masked in zip(ROOTS, bindings):
        start = 1000000 * r % 3000000000 + 1070000
        rng = random.Random(551000 + r)
        flow = []
        for phase in range(2):
            rows = [(case, i) for case in STREAM for i in range(24)]
            rng.shuffle(rows)
            flow.extend(
                setup(start + 10000 + 1000 * phase + j, i, c)
                for j, (c, i) in enumerate(rows)
            )
        ids[str(r)] = dict(
            binding=masked,
            train=[
                setup(start + i, i, "base" if i % 2 == 0 else "no_source")
                for i in range(64)
            ],
            qual=[setup(start + 100 + i, i, "base") for i in range(24)],
            check=[setup(start + 200 + i, i, "no_source") for i in range(32)],
            panel=[
                [setup(start + 1000 + i, i, c) for c in CONDITIONS] for i in range(24)
            ],
            flow=flow,
        )
    return json.loads(json.dumps(ids))


def atlas():
    tex = engine.Textures(constants.root / "assets")
    return np.array([tex.get(n, (7, 7))[:, :, :3] for n in TILES], np.float32)


def tile(frame, refs):
    patch = frame[35:42, 28:35].transpose(1, 0, 2)
    return int(np.argmin(((patch - refs) ** 2).mean(axis=(1, 2, 3))))


def decode(frame, refs):
    patches = frame[:63].reshape(9, 7, 9, 7, 3).transpose(2, 0, 3, 1, 4)
    index = ((patches[:, :, None] - refs) ** 2).mean(axis=(-1, -2, -3)).argmin(axis=2)
    index[4, 4] = 0
    coords = {
        name: [tuple(map(int, v - 4)) for v in np.argwhere(index == i)]
        for i, name in enumerate(TILES)
        if i
    }
    assert len(coords["sand"]) == len(coords["table"]) == 1
    return coords


def chooser(q, idx, rng=None, ablate=False):
    allowed = [k for k in range(4) if not (ablate and k == 2)]
    best = max(q[idx][k] for k in allowed)
    top = [k for k in allowed if q[idx][k] == best]
    if rng is None:
        return top[0]
    return rng.choice(allowed if rng.random() < 0.35 else top)


def policy_state(rgb, inv, refs):
    kind = tile(rgb, refs)
    assert kind in (0, 1, 5)
    return (0, 1, 5).index(kind) * 2 + int(inv["stone"] > 0)


def run(env, refs, item, mode, net=None, q=None, rng=None, given=False):
    s, t, f = map(tuple, item["board"])
    walls = set(map(tuple, item["trees"]))
    tiles = {s: "sand", t: "table", **{p: "tree" for p in walls}}
    if item["furnace"]:
        tiles[f] = "furnace"
    if item["mine"]:
        tiles[0, 1] = "stone"
    install(env, item["seed"], tiles)
    env._player.inventory.update(stone=item["reserve"], wood=int(given))
    inv = env._player.inventory.copy()
    frame = env._obs()
    vis = decode(frame, refs)
    assert vis["sand"] == [s] and vis["table"] == [t] and set(vis["tree"]) == walls
    assert vis["furnace"] == ([f] if item["furnace"] else []) and vis["stone"] == (
        [(0, 1)] if item["mine"] else []
    )
    board = (vis["sand"][0], vis["table"][0], *vis["furnace"])
    walls = set(vis["tree"])
    rec = dict(
        actions=[],
        inventory=[],
        states=[],
        initial=sha256(frame.tobytes()).hexdigest(),
        first=None,
        recovery=0,
        crafted=False,
        success=False,
    )
    p, facing = ZERO, 3

    def act(action):
        nonlocal frame, inv, p, facing
        assert len(rec["actions"]) < 9
        rec["actions"].append(action)
        frame, inv = step(env, action)
        rec["inventory"].append(
            [int(inv[k]) for k in ("wood", "stone", "wood_pickaxe", "sapling")]
        )
        if action in ACTIONS[:4]:
            facing = ACTIONS.index(action)
            p = add(p, DIRS[facing])
            assert tuple(env._player.pos) == add(p, (12, 12))

    def done(reason):
        rec["reason"] = reason
        rec["success"] = reason == "hit"
        return rec

    if mode != "A":
        if not given:
            if vis["stone"]:
                act("do")
                rec["first"] = int(inv["wood"] > 0)
            rec["first_wood"] = int(inv["wood"] > 0)
            if not inv["wood"] and mode not in ("old", "C"):
                for i in range(4):
                    idx = policy_state(frame, inv, refs)
                    if mode == "manual":
                        a = 1 if idx // 2 == 2 else 2
                    elif mode == "random":
                        a = rng.randrange(4)
                    else:
                        a = chooser(
                            q, idx, rng if mode == "train" else None, mode == "no_place"
                        )
                    rec["states"].append(idx)
                    act(OPTIONS[a])
                    rec["recovery"] += 1
                    if mode == "train":
                        reward = float(inv["wood"] > 0) - 0.02
                        continuation = (
                            0
                            if inv["wood"] or i == 3
                            else max(q[policy_state(frame, inv, refs)])
                        )
                        q[idx][a] += 0.3 * (reward + 0.9 * continuation - q[idx][a])
                    if inv["wood"]:
                        break
        if mode in ("train", "check"):
            return done("wood" if inv["wood"] else "dry")
        if not inv["wood"]:
            return done("dry")
        act("make_wood_pickaxe")
        rec["crafted"] = bool(inv["wood_pickaxe"])
        if not rec["crafted"]:
            return done("craft_fail")
    assert len(board) == 3
    if mode == "C":
        blocked = set(board) | walls | {front(board)}
        seq = search(board[0], ZERO, tuple(sorted(blocked)), "C")
        if not seq or seq[0] != 4 or len(seq) - 1 + len(rec["actions"]) > 9:
            return done("no_path")
        seq = iter(seq[1:])
    while len(rec["actions"]) < 9:
        a = next(seq) if mode == "C" else sample_action(net, board, walls, p, facing)
        act(ACTIONS[a])
        if a == 4:
            return done("extra_craft")
        if a == 5:
            if add(p, DIRS[facing]) != board[0]:
                return done("off_target")
            assert tuple(env._player.pos + env._player.facing) == add(
                board[0], (12, 12)
            )
            if mode == "A":
                return done("hit")
            assert inv["wood_pickaxe"] > 0 and inv["sapling"] == 1
            return done("hit")
    return done("timeout")


def train(env, refs, ids, nets, ck):
    all_rows = {}
    for r, roles in ids.items():
        q = [[0.0] * 4 for _ in range(6)]
        rng = random.Random(241700 + int(r))
        records = []
        saves = {}
        for i in range(65):
            if i in SAVES:
                path = ck / f"{r}-{i}.json"
                dump(path, q)
                saves[i] = sha256(path.read_bytes()).hexdigest()
            if i < 64:
                records.append(run(env, refs, roles["train"][i], "train", q=q, rng=rng))
        qual = {
            k: [
                run(env, refs, item, k, nets[r] if k == "old" else None, given=True)
                for item in roles["qual"]
            ]
            for k in ("old", "C")
        }
        check = [run(env, refs, item, "check", q=q) for item in roles["check"]]
        approved = sum(x["reason"] == "wood" for x in check) >= 16
        print(
            r,
            approved,
            sum(x["reason"] == "wood" for x in check),
            [sum(x["success"] for x in rows) for rows in qual.values()],
            flush=True,
        )
        all_rows[r] = dict(
            training=records, qual=qual, check=check, approved=approved, saves=saves
        )
    return all_rows


def evaluate(env, refs, roles, net, qs, approved, phase):
    if phase == "panel":
        data = []
        for cells in roles["panel"]:
            for item in cells:
                case = item["case"]
                arms = ["old", "C", "q64"]
                if case in ("base", "no_source"):
                    arms += ["q0", "q4", "q16", "random", "manual", "no_place"]
                if case in ("base", "front_wall", "side_wall"):
                    arms += ["A"]
                results = {}
                for arm in arms:
                    results[arm] = run(
                        env,
                        refs,
                        item,
                        arm,
                        net if arm != "C" else None,
                        q=qs.get(arm, qs["q64"]),
                        rng=(
                            random.Random(item["seed"] + 1409000)
                            if arm == "random"
                            else None
                        ),
                    )
                data.append(results)
        return data
    results = []
    for i, item in enumerate(roles["flow"]):
        arm = "q64" if i >= 96 and approved else "old"
        results.append(
            dict(
                A=run(env, refs, item, "A", net),
                B=run(env, refs, item, arm, net, q=qs["q64"]),
                C=run(env, refs, item, "C"),
            )
        )
    return results


def main(out, ck, source, meta, phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    ids = identity()
    if phase == "train":
        out.mkdir()
        ck.mkdir()
        dump(out / "ids.json", ids)
    else:
        assert phase in ("panel", "flow") and ids == json.loads(
            (out / "ids.json").read_text()
        )
    refs = atlas()
    nets = policies(source, json.loads(meta.read_text()))
    env = create(out, WORLD)
    if phase == "train":
        dump(out / "train.json", train(env, refs, ids, nets, ck))
    else:
        tr = json.loads((out / "train.json").read_text())
        for r, roles in ids.items():
            qs = {}
            for i, expected in tr[r]["saves"].items():
                file = ck / f"{r}-{i}.json"
                assert sha256(file.read_bytes()).hexdigest() == expected
                qs["q" + i] = json.loads(file.read_text())
            rows = evaluate(env, refs, roles, nets[r], qs, tr[r]["approved"], phase)
            dump(out / f"{phase}-{r}.json", rows)
            print(phase, r, len(rows), flush=True)
    dump(
        out / f"{phase}-run.json",
        dict(
            python=sys.version,
            device="cpu",
            torch=torch.__version__,
            numpy=np.__version__,
            seconds=time.monotonic() - start,
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
