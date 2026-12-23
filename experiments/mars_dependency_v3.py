"""Same target and tool intervention, shared terminal controller vs independent access."""

from collections import deque
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from experiments.mars_repair_v2 import create, inputs, station
from experiments.mars_sand_v1 import (
    ACTIONS,
    BLOCKS,
    DIRS,
    ROOTS,
    WORLDS,
    ZERO,
    add,
    constants,
    dump,
    engine,
    logits,
    model,
    reference,
    reset,
    step,
)

# Relative coordinates along the radial and lateral axes. h=0: facilities lie along radial.
FAMILIES = {
    "cal": [(2, 0, 1, 0), (2, -1, 2, 1), (3, 1, 1, 0)],
    "qual": [(2, -1, 1, 0), (2, 0, 3, 0), (3, 0, 1, 0)],
    "test": [(2, 0, 2, 0), (2, 1, 2, 1), (4, 0, 1, 0), (4, 1, 1, 0)],
}
ROUTES = ("A", "B", "C", "P")


def layout(shape, v):
    d, x, y, h = shape
    u = DIRS[v % 4]
    side = (-u[1], u[0])
    if v & 4:
        side = tuple(-z for z in side)
    w = add(add(ZERO, u, x), side, y)
    off = side if h else u
    sand = add(ZERO, u, d)
    board = [sand, add(w, off), add(w, off, -1)]
    if v & 8:
        board[1:] = board[:0:-1]
    return board, [add(sand, u, -1), add(sand, side)]


def identities():
    data = {}
    for r in ROOTS:
        rng = random.Random(739100 + r)
        data[str(r)] = {}
        for role, shapes in FAMILIES.items():
            items = []
            start = {"test": 5000, "cal": 2000, "qual": 1000}[role] + r * 200000
            for j, sh in enumerate(shapes):
                for i, v in enumerate(
                    rng.sample(range(16), 8 if role == "qual" else 2)
                ):
                    board, sites = layout(sh, v)
                    for w in range(3) if role == "test" else [(j + i) % 3]:
                        seed = start + 3 * len(items)
                        for z in [0] if role == "qual" else range(4):
                            items.append(
                                dict(
                                    shape=sh,
                                    v=v,
                                    world=w,
                                    seed=seed,
                                    board=board,
                                    trees=[
                                        p for k, p in enumerate(sites) if z & (1 << k)
                                    ],
                                    z=z,
                                )
                            )
            data[str(r)][role] = items
    return data


def front(board):
    return tuple(int(np.sign(x)) * (abs(x) - 1) for x in board[0])


def route_path(board, trees, mode):
    """Public vector of primitive actions. A refusal to plan is a recorded no-path."""
    sand = board[0]
    w = station(board)
    blocked = set(board) | set(trees)
    if mode in ("C", "B"):
        blocked.add(front(board))
    if mode == "B":
        # Leave both lateral approach squares unused on the workshop trip.
        dx, dy = sand
        d = (int(np.sign(dy)), int(np.sign(dx)))
        blocked.update((add(sand, d), add(sand, d, -1)))
    return search(sand, w, tuple(sorted(blocked)), mode)


@lru_cache(None)
def search(sand, w, blocked, mode):
    todo = deque([(ZERO, 3, False, ())])
    seen = set()
    while todo:
        p, f, tool, moves = todo.popleft()
        if (p, f, tool) in seen:
            continue
        seen.add((p, f, tool))
        if p == w and not tool:
            if mode == "B":
                return moves + (4,) + tuple(a ^ 1 for a in moves[::-1])
            todo.append((p, f, True, moves + (4,)))
        if tool and add(p, DIRS[f]) == sand:
            if mode != "C" or sum(a * b for a, b in zip(DIRS[f], sand)) == 0:
                if len(moves) < 9:
                    return moves + (5,)
        if len(moves) >= 8:
            continue
        for a, d in enumerate(DIRS):
            q = add(p, d)
            if q not in blocked and max(map(abs, q)) <= 4:
                todo.append((q, a, tool, moves + (a,)))
    return None


def refs():
    atlas = engine.Textures(constants.root / "assets")
    return np.array(
        [atlas.get(name, (7, 7))[:, :, :3] for name in (*BLOCKS, "tree")], np.float32
    )


def perceive(rgb, atlas):
    blocks = rgb[:63].reshape(9, 7, 9, 7, 3).transpose(2, 0, 3, 1, 4)
    ids = ((blocks[:, :, None] - atlas) ** 2).mean(axis=(-3, -2, -1)).argmin(axis=2)
    ids[4, 4] = 0
    coords = [
        tuple(tuple(map(int, p - 4)) for p in np.argwhere(ids == k))
        for k in range(1, 5)
    ]
    assert all(len(group) == 1 for group in coords[:3])
    return tuple(group[0] for group in coords[:3]), coords[-1]


def sample_action(net, board, trees, p, f):
    x = inputs(board, p, f, False)
    for a, d in enumerate(DIRS):
        if add(p, d) in trees:
            x[a, 0] = 0
    with torch.no_grad():
        return int(logits(net, x).argmax())


def play(env, item, mode, atlas, net=None):
    assert (net is not None) == (mode in ("A", "B"))
    tiles = dict(zip(map(tuple, item["board"]), BLOCKS[1:]))
    tiles.update({tuple(p): "tree" for p in item["trees"]})
    rgb, inv = reset(env, item["seed"], tiles)
    board, trees = perceive(rgb, atlas)
    assert board == tuple(map(tuple, item["board"])) and set(trees) == set(
        map(tuple, item["trees"])
    )
    seq = () if mode == "A" else route_path(board, trees, mode)
    rec = dict(
        frame=sha256(rgb.tobytes()).hexdigest(), actions=[], stocks=[], calls=0, y=None
    )
    if seq is None:
        assert mode in ("C", "P")
        return dict(rec, reason="unavailable")
    p, f = ZERO, 3
    reason = "timeout"
    for i in range(9):
        if i < len(seq):
            a = seq[i]
        else:
            assert mode in ("A", "B")
            if mode == "B" and i == len(seq):
                assert p == ZERO and inv["wood_pickaxe"] == 1
            a = sample_action(net, board, trees, p, f)
            rec["calls"] += 1
        _, inv = step(env, ACTIONS[a])
        rec["actions"].append(a)
        rec["stocks"].append([int(inv[k]) for k in ("wood", "wood_pickaxe", "sapling")])
        if a < 4:
            p, f = add(p, DIRS[a]), a
            assert tuple(env._player.pos) == add(p, (12, 12))
        elif a == 4:
            if (
                mode == "A"
                or p != station(board)
                or not inv["wood_pickaxe"]
                or rec["actions"].count(4) != 1
            ):
                reason = "invalid_craft"
                break
        else:
            if add(p, DIRS[f]) != board[0] or bool(inv["wood_pickaxe"]) != (
                mode != "A"
            ):
                reason = "miss"
            else:
                assert tuple(env._player.pos + env._player.facing) == add(
                    board[0], (12, 12)
                )
                rec["y"] = int(inv["sapling"])
                reason = "valid"
            break
    return dict(rec, reason=reason)


def policies(src, metadata):
    nets = {}
    for r in ROOTS:
        row = next(t for t in metadata if t["root"] == r and t["arm"] == 0)
        fn = src / f"{r}-0.pt"
        assert row["passed"] and sha256(fn.read_bytes()).hexdigest() == row["sha"]
        net = model(r)
        net.load_state_dict(torch.load(fn, weights_only=True))
        nets[str(r)] = net.eval()
    return nets


def run(out, src, meta, phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    clock = time.monotonic()
    ids = json.loads(json.dumps(identities()))
    if phase == "prepare":
        out.mkdir()
        dump(out / "ids.json", ids)
        roles = ("qual", "cal")
    elif phase == "test":
        assert ids == json.loads((out / "ids.json").read_text())
        roles = ("test",)
    else:
        raise ValueError(phase)
    nets = policies(src, json.loads(meta.read_text()))
    atlas = refs()
    for w, name in enumerate(WORLDS):
        env = create(out, name)
        rows = []
        for r, parts in ids.items():
            for role in roles:
                for i, item in enumerate(parts[role]):
                    if item["world"] != w:
                        continue
                    runs = {
                        k: play(
                            env, item, k, atlas, nets[r] if k in ("A", "B") else None
                        )
                        for k in ROUTES
                    }
                    truth = None
                    if role == "test":
                        truth = [
                            reference(env, item["seed"] + j + 1, 1, bool(j))
                            for j in (0, 1)
                        ]
                    rows.append(dict(root=r, role=role, i=i, runs=runs, truth=truth))
        dump(out / f"{phase}-{w}.json", rows)
        print(phase, name, len(rows), flush=True)
    dump(
        out / f"{phase}-runtime.json",
        dict(
            seconds=time.monotonic() - clock,
            device="cpu",
            torch=torch.__version__,
            python=sys.version,
            numpy=np.__version__,
        ),
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:4]), sys.argv[4])
