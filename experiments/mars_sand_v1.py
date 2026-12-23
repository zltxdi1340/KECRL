"""Isolated native Mars diagnostic for a cheap sample and a crafted intervention."""

from collections import deque
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from mars import engine, constants

from experiments.mars_preflight_v1 import build, install, step

WORLDS = ("default", "world_npc_ach", "world_terr_npc_ach")
ROOTS = range(3211, 3219)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTIONS = ("move_left", "move_right", "move_up", "move_down", "make_wood_pickaxe", "do")
BLOCKS = ("grass", "sand", "table", "furnace")
ROLES = dict(support=[(2, 2), (3, 3)], qualification=[(2, 3)], stream=[(3, 2)])
ZERO = (0, 0)


def add(p, q, s=1):
    return (p[0] + s * q[0], p[1] + s * q[1])


def dist(p, q):
    return sum(abs(a - b) for a, b in zip(p, q))


def unit(p):
    n = dist(p, ZERO)
    return (p[0] // n, p[1] // n)


def boards(role):
    result = []
    for (k, d), w, t, side in product(ROLES[role], DIRS, DIRS, (-1, 1)):
        if w == t:
            continue
        middle = add(ZERO, w, k)
        ortho = (w[1], -w[0])
        result.append(
            (add(ZERO, t, d), add(middle, ortho, side), add(middle, ortho, -side))
        )
    return result


def geometry(board):
    sand, table, furnace = board
    middle = tuple((x + y) // 2 for x, y in zip(table, furnace))
    return add(sand, unit(sand), -1), add(middle, unit(middle), -1)


def expert(board, arm):
    # Public route to a square adjacent to both facilities, then face the sand.
    sand, table, furnace = board
    todo = deque([(ZERO, 3, False, [])])
    seen = set()
    while todo:
        pos, f, tool, path = todo.popleft()
        if (pos, f, tool) in seen:
            continue
        seen.add((pos, f, tool))
        if tool == arm and add(pos, DIRS[f]) == sand:
            return path + [5]
        if len(path) >= 8:
            continue
        if arm and not tool and adjacent(pos, board):
            todo.append((pos, f, True, path + [4]))
        for a, d in enumerate(DIRS):
            q = add(pos, d)
            if q not in board and max(map(abs, q)) <= 3:
                todo.append((q, a, tool, path + [a]))
    raise ValueError(board)


def adjacent(p, board):
    return all(max(abs(x - y) for x, y in zip(p, obj)) <= 1 for obj in board[1:])


def textures():
    atlas = engine.Textures(constants.root / "assets")
    return np.array([atlas.get(name, (7, 7))[:, :, :3] for name in BLOCKS], np.float32)


def perceive(rgb, refs):
    tiles = rgb[:49, 7:56].reshape(7, 7, 7, 7, 3).transpose(2, 0, 3, 1, 4)
    labels = ((tiles[:, :, None] - refs) ** 2).mean(axis=(-3, -2, -1)).argmin(axis=2)
    labels[3, 3] = 0
    assert all((labels == i).sum() == 1 for i in (1, 2, 3))
    return tuple(tuple(map(int, np.argwhere(labels == i)[0] - 3)) for i in (1, 2, 3))


def features(board, p, f, need):
    sample, work = geometry(board)
    rows = []
    for a in range(6):
        q = add(p, DIRS[a]) if a < 4 else p
        legal = q not in board and max(map(abs, q)) <= 3
        base = [
            a < 4,
            a == 4,
            a == 5,
            dist(p, sample) - dist(q, sample),
            dist(p, work) - dist(q, work),
            a == 4 and adjacent(p, board),
            a == 5 and add(p, DIRS[f]) == board[0],
            int(q[0] == sample[0]) + int(q[1] == sample[1]),
            int(q[0] == work[0]) + int(q[1] == work[1]),
        ]
        rows.append([legal] + base + [x * int(need) for x in base])
    return torch.tensor(rows, dtype=torch.float32)


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(18, 24), nn.Tanh(), nn.Linear(24, 1))


def logits(net, x):
    return net(x[..., 1:]).squeeze(-1).masked_fill(x[..., 0] == 0, -torch.inf)


def reset(env, seed, tiles, wood=1, tool=False):
    # The installer is the only writer of initial conditions.
    install(env, seed, tiles, "wood_pickaxe" if tool else None)
    env._player.inventory["wood"] = wood
    return env._obs(), env._player.inventory.copy()


def reference(env, seed, wood, tool):
    _, prev = reset(env, seed, {(0, 1): "sand"}, wood, tool)
    _, inv = step(env, "do")
    return int(inv["sapling"] - prev["sapling"])


def run(env, seed, layout, arm, refs, net=None, demo=None):
    rgb, start = reset(env, seed, dict(zip(layout, BLOCKS[1:])))
    board = perceive(rgb, refs)
    assert board == layout
    script = expert(board, arm) if net is None else None
    p, f = ZERO, 3
    inv = start
    actions = []
    inventory = []
    reason = "timeout"
    for i in range(9):
        x = features(board, p, f, arm and not inv["wood_pickaxe"])
        if script is not None:
            a = script[i]
            if demo is not None:
                demo.append((x, a))
        else:
            with torch.no_grad():
                a = int(logits(net, x).argmax())
        assert x[a, 0]
        actions.append(a)
        _, inv = step(env, ACTIONS[a])
        inventory.append([int(inv[n]) for n in ("wood", "wood_pickaxe", "sapling")])
        if a < 4:
            p, f = add(p, DIRS[a]), a
            assert tuple(env._player.pos) == add(p, (12, 12))
        elif a == 4:
            if (
                not arm
                or not adjacent(p, board)
                or not inv["wood_pickaxe"]
                or actions.count(4) != 1
            ):
                reason = "invalid_craft"
                break
        else:
            if add(p, DIRS[f]) != board[0]:
                reason = "miss"
            elif bool(inv["wood_pickaxe"]) != bool(arm):
                reason = "wrong_condition"
            else:
                assert tuple(env._player.pos + env._player.facing) == add(
                    board[0], (12, 12)
                )
                reason = "valid"
            break
    return dict(
        seed=seed,
        actions=actions,
        inventory=inventory,
        reason=reason,
        y=int(inv["sapling"] - start["sapling"]) if reason == "valid" else None,
        frame=sha256(rgb.tobytes()).hexdigest(),
    )


def dump(file, data):
    with file.open("x") as fp:
        json.dump(data, fp, sort_keys=True)


def train(out, ck, refs):
    out.mkdir()
    ck.mkdir()
    dump(out / "layouts.json", {k: boards(k) for k in ROLES})
    calibration = []
    for j, w in enumerate(WORLDS):
        env = build(w, out, 100)
        for i in range(8):
            seed = 8100000 + 100 * j + 2 * i
            calibration.append(
                [reference(env, seed, 1, False), reference(env, seed + 1, 1, True)]
            )
    dump(out / "calibration.json", calibration)
    # Most restrictive workshop, no information about deployment world identity.
    env = build(WORLDS[-1], out, 101)
    records = []
    for r in ROOTS:
        net = model(r)
        for k in (0, 1):
            base = 10000 * r + 1000 * k
            demo = []
            support = [
                run(env, base + i, b, k, refs, demo=demo)
                for i, b in enumerate(boards("support"))
            ]
            assert all(row["y"] is not None for row in support)
            x = torch.stack([x for x, _ in demo])
            y = torch.tensor([a for _, a in demo])
            opt = torch.optim.Adam(net.parameters(), lr=0.03)
            for _ in range(160):
                loss = nn.functional.cross_entropy(logits(net, x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            filename = ck / f"{r}-{k}.pt"
            torch.save(net.state_dict(), filename)
            qual = [
                run(env, base + 100 + i, b, k, refs, net)
                for i, b in enumerate(boards("qualification"))
            ]
            hits = sum(q["y"] is not None for q in qual)
            print(r, k, hits, flush=True)
            records.append(
                dict(
                    root=r,
                    arm=k,
                    support=support,
                    qualification=qual,
                    hits=hits,
                    passed=hits >= 18,
                    adam=opt.defaults,
                    loss=loss.item(),
                    updates=int(next(iter(opt.state.values()))["step"]),
                    sha=sha256(filename.read_bytes()).hexdigest(),
                )
            )
    dump(out / "train.json", records)


def stream_identity():
    ids = []
    for r in ROOTS:
        rng = random.Random(r + 9100000)
        for i in range(64):
            ids.append(
                dict(
                    root=r,
                    index=i,
                    board=rng.randrange(24),
                    world=rng.randrange(3),
                    seed=r * 10000 + 3000 + 10 * i,
                )
            )
    return ids


def evaluate(out, ck, refs):
    train_rows = json.loads((out / "train.json").read_text())
    nets = {}
    for row in train_rows:
        r, k = row["root"], row["arm"]
        fn = ck / f"{r}-{k}.pt"
        assert sha256(fn.read_bytes()).hexdigest() == row["sha"]
        net = model(r)
        net.load_state_dict(torch.load(fn, weights_only=True))
        nets[r, k] = net.eval()
    cases = json.loads((out / "ids.json").read_text())
    assert cases == stream_identity()
    for j, w in enumerate(WORLDS):
        env = build(w, out, 101)
        for row in cases:
            if row["world"] != j:
                continue
            r, s = row["root"], row["seed"]
            board = boards("stream")[row["board"]]
            branches = {
                "A": (0, nets[r, 0]),
                "B": (1, nets[r, 1]),
                "coldB": (1, nets[r, 0]),
                "coldA": (0, model(r)),
                "ruleA": (0, None),
                "ruleB": (1, None),
            }
            row["runs"] = {
                key: run(env, s, board, arm, refs, net)
                for key, (arm, net) in branches.items()
            }
            row["truth"] = [
                reference(env, s + 1, 1, False),
                reference(env, s + 2, 1, True),
            ]
            row["control"] = [
                reference(env, s + 3, 0, False),
                reference(env, s + 4, 0, True),
            ]
        print(w, flush=True)
    dump(out / "cases.json", cases)


if __name__ == "__main__":
    out, ck = map(Path, sys.argv[1:3])
    phase = sys.argv[3]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.monotonic()
    if phase == "train":
        train(out, ck, textures())
        dump(out / "ids.json", stream_identity())
    elif phase == "evaluate":
        evaluate(out, ck, textures())
    else:
        raise ValueError(phase)
    dump(
        out / (phase + "-runtime.json"),
        dict(
            seconds=time.monotonic() - started,
            torch=torch.__version__,
            numpy=np.__version__,
            python=sys.version,
            device="cpu",
        ),
    )
