"""Isolated Mars v2: pilot, matched demonstrations, qualification, and new streams."""

from collections import deque
from hashlib import sha256
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import json
import random
import sys
import time

import numpy as np
import torch
from torch import nn
import mars
from experiments.mars_sand_v1 import (
    BLOCKS,
    ACTIONS,
    DIRS,
    ROOTS,
    WORLDS,
    ZERO,
    add,
    adjacent,
    dist,
    dump,
    features,
    logits,
    model,
    reference,
    reset,
    step,
    textures,
)
from experiments.mars_preflight_v1 import build

GROUPS = ("opposite", "right", "oblique")
BRANCHES = ("A", "old", "local", "full", "switch", "back", "shortest")


def shapes():
    families = {g: [] for g in GROUPS}
    for d, x, y, t in product((2, 3, 4), range(-3, 4), range(4), (1, -1)):
        if not (0 < abs(x) + y <= (8 - d) // 2) or (not y and (x >= 0 or t < 0)):
            continue
        if any((i, 0) in [(x + 1, y + t), (x - 1, y - t)] for i in range(d + 1)):
            continue
        g = GROUPS[0 if not y else 1 if x == 0 else 2]
        families[g].append((d, x, y, t))
    result = {}
    for g, pool in families.items():
        random.Random(70152).shuffle(pool)
        result[g] = dict(
            probe=pool[:2], support=pool[2:4], qual=pool[4:6], test=pool[6:]
        )
        assert len(pool) > 6
    return result


def scene(g, shape, variant, seed):
    d, x, y, t = shape
    u = DIRS[variant % 4]
    v = (-u[1], u[0])
    if variant & 4:
        v = add(ZERO, v, -1)
    stand = add(add(ZERO, u, x), v, y)
    off = add(u, v, t)
    tiles = [add(ZERO, u, d), add(stand, off), add(stand, off, -1)]
    if variant & 8:
        tiles[1:] = tiles[:0:-1]
    return dict(group=g, shape=shape, variant=variant, seed=seed, board=tiles)


def manifests():
    groups = shapes()
    all_ids = {}
    for r in ROOTS:
        rng = random.Random(620000 + r)
        roles = {}
        for phase, base, n in [
            ("probe", 1000, 3),
            ("support", 2000, 2),
            ("qual", 3000, 3),
        ]:
            rows = []
            for g in GROUPS:
                for sh in groups[g][phase]:
                    for variant in rng.sample(range(16), n):
                        rows.append(
                            scene(g, sh, variant, r * 100000 + base + len(rows))
                        )
            roles[phase] = rows
        rows = []
        for i in range(128):
            if i % 3 == 0:
                order = rng.sample(GROUPS, 3)
            g = order[i % 3]
            item = scene(
                g,
                rng.choice(groups[g]["test"]),
                rng.randrange(16),
                r * 100000 + 4000 + 5 * i,
            )
            rows.append(dict(item, world=rng.randrange(3)))
        all_ids[str(r)] = dict(roles, test=rows)
    return all_ids


def create(out, world):
    # Reuse the upstream-config copy guard; make a 9 x 9 public material view.
    folder = build(world, out, 302)._world
    assert folder.area == (24, 24)
    return mars.Env(
        area=(24, 24),
        view=(9, 11),
        size=(63, 77),
        length=16,
        seed=302,
        reward=False,
        args=SimpleNamespace(gen_world=False, load_world=out / world),
    )


def decode(rgb, refs):
    blocks = rgb[:63].reshape(9, 7, 9, 7, 3).transpose(2, 0, 3, 1, 4)
    codes = ((blocks[:, :, None] - refs) ** 2).mean(axis=(-3, -2, -1)).argmin(axis=2)
    codes[4, 4] = 0
    assert all((codes == i).sum() == 1 for i in (1, 2, 3))
    return tuple(tuple(map(int, np.argwhere(codes == i)[0] - 4)) for i in (1, 2, 3))


def station(board):
    return tuple((a + b) // 2 for a, b in zip(*board[1:]))


def inputs(board, p, f, need):
    # Same column semantics, now a unique shared station and a wider legal grid.
    x = features(board, p, f, need)
    goal = station(board)
    for a in range(6):
        q = add(p, DIRS[a]) if a < 4 else p
        x[a, 0] = int(q not in board and max(map(abs, q)) <= 4)
        x[a, 5] = dist(p, goal) - dist(q, goal)
        x[a, 9] = sum(int(v == w) for v, w in zip(q, goal))
    x[:, 10:] = x[:, 1:10] * int(need)
    return x


def path(board, arm, via_origin=False):
    sand = board[0]
    goal = station(board)
    todo = deque([(ZERO, 3, False, [])])
    seen = set()
    while todo:
        p, f, tool, seq = todo.popleft()
        if (p, f, tool) in seen:
            continue
        seen.add((p, f, tool))
        if tool == arm and add(p, DIRS[f]) == sand:
            return seq + [5]
        if arm and p == goal and not tool:
            if via_origin:
                return seq + [4] + [a ^ 1 for a in reversed(seq)] + path(board, False)
            todo.append((p, f, True, seq + [4]))
        if len(seq) < 8:
            for a, d in enumerate(DIRS):
                q = add(p, d)
                if q not in board and max(map(abs, q)) <= 4:
                    todo.append((q, a, tool, seq + [a]))
    raise ValueError(board)


def play(env, item, refs, name, nets, demos=None):
    rgb, inv = reset(
        env, item["seed"], dict(zip(map(tuple, item["board"]), BLOCKS[1:]))
    )
    board = decode(rgb, refs)
    assert board == tuple(map(tuple, item["board"]))
    script = (
        path(board, True, name == "teacher")
        if name in ("teacher", "shortest")
        else None
    )
    if script:
        assert len(script) <= 9
    p, f = ZERO, 3
    actions, stocks, back = [], [], []
    home = False
    stage = "timeout"
    for i in range(9):
        tool = bool(inv["wood_pickaxe"])
        if tool and p == ZERO:
            home = True
        x = inputs(board, p, f, name != "A" and not tool)
        if script:
            a = script[i]
            if demos is not None:
                demos.append((x, a, tool and not home))
        elif name == "back" and back:
            a = back.pop()
        else:
            use = name
            if name in ("local", "switch", "back"):
                use = "A" if home else ("local" if tool and name == "local" else "old")
            with torch.no_grad():
                a = int(logits(nets[use], x).argmax())
        assert x[a, 0]
        _, inv = step(env, ACTIONS[a])
        stocks.append([int(inv[t]) for t in ("wood", "wood_pickaxe", "sapling")])
        if name == "back" and a == 4 and not tool:
            back = [v ^ 1 for v in actions]
        actions.append(a)
        if a < 4:
            p, f = add(p, DIRS[a]), a
            assert tuple(env._player.pos) == add(p, (12, 12))
        elif a == 4:
            if name == "A" or tool or not adjacent(p, board) or not inv["wood_pickaxe"]:
                stage = "invalid"
                break
        else:
            if add(p, DIRS[f]) == board[0] and tool == (name != "A"):
                assert tuple(env._player.pos + env._player.facing) == add(
                    board[0], (12, 12)
                )
                stage = "valid"
            else:
                stage = "invalid"
            break
    if stage != "valid":
        if name == "A":
            stage = "sample"
        elif not inv["wood_pickaxe"]:
            stage = "pre"
        elif home or add(p, DIRS[f]) == board[0]:
            stage = "sample"
        else:
            stage = "return"
    return dict(
        actions=actions,
        stocks=stocks,
        frame=sha256(rgb.tobytes()).hexdigest(),
        stage=stage,
        y=stocks[-1][-1] if stage == "valid" else None,
    )


def restore(root, src, metadata):
    nets = {}
    for k, key in enumerate(("A", "old")):
        fn = src / f"{root}-{k}.pt"
        ref = next(v for v in metadata if v["root"] == root and v["arm"] == k)
        assert ref["passed"] and sha256(fn.read_bytes()).hexdigest() == ref["sha"]
        net = model(root)
        net.load_state_dict(torch.load(fn, weights_only=True))
        nets[key] = net.eval()
    return nets


def learn(out, ck, source, meta, refs, ids):
    env = create(out, WORLDS[2])
    history = {}
    for r in ROOTS:
        roles = ids[str(r)]
        nets = restore(r, source, meta)
        demos = []
        pilot = [play(env, i, refs, "old", nets) for i in roles["probe"]]
        support = [play(env, i, refs, "teacher", nets, demos) for i in roles["support"]]
        assert all(row["stage"] == "valid" for row in support)
        updates = {}
        for key in ("local", "full"):
            net = model(r)
            net.load_state_dict(nets["old"].state_dict())
            keep = [(x, a) for x, a, local in demos if local or key == "full"]
            x = torch.stack([x for x, _ in keep])
            y = torch.tensor([a for _, a in keep])
            opt = torch.optim.Adam(net.parameters(), lr=0.01)
            for _ in range(64):
                loss = nn.functional.cross_entropy(logits(net, x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            nets[key] = net.eval()
            file = ck / f"{r}-{key}.pt"
            torch.save(net.state_dict(), file)
            updates[key] = dict(
                examples=len(y),
                adam=opt.defaults,
                loss=loss.item(),
                steps=int(next(iter(opt.state.values()))["step"]),
                sha=sha256(file.read_bytes()).hexdigest(),
            )
        q = {b: [play(env, i, refs, b, nets) for i in roles["qual"]] for b in BRANCHES}
        print(
            r,
            {k: sum(x["stage"] == "valid" for x in v) for k, v in q.items()},
            flush=True,
        )
        history[str(r)] = dict(probe=pilot, support=support, updates=updates, qual=q)
    dump(out / "train.json", history)


def evaluate(out, ck, source, meta, refs, ids):
    training = json.loads((out / "train.json").read_text())
    streams = {str(r): [{} for _ in range(128)] for r in ROOTS}
    for w, world in enumerate(WORLDS):
        env = create(out, world)
        for r in ROOTS:
            nets = restore(r, source, meta)
            for key in ("local", "full"):
                fn = ck / f"{r}-{key}.pt"
                assert (
                    sha256(fn.read_bytes()).hexdigest()
                    == training[str(r)]["updates"][key]["sha"]
                )
                net = model(r)
                net.load_state_dict(torch.load(fn, weights_only=True))
                nets[key] = net.eval()
            for j, item in enumerate(ids[str(r)]["test"]):
                if item["world"] != w:
                    continue
                runs = {b: play(env, item, refs, b, nets) for b in BRANCHES}
                truth = [
                    reference(env, item["seed"] + k + 1, 1, bool(k)) for k in range(2)
                ]
                streams[str(r)][j] = dict(runs=runs, truth=truth)
        dump(
            out / f"world-{w}.json",
            {
                r: {
                    i: x
                    for i, x in enumerate(rows)
                    if x and ids[r]["test"][i]["world"] == w
                }
                for r, rows in streams.items()
            },
        )
        print(world, flush=True)


def main(out, ck, source, meta, phase):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    ids = json.loads(json.dumps(manifests()))
    if phase == "learn":
        out.mkdir()
        ck.mkdir()
        dump(out / "ids.json", ids)
        fn = learn
    elif phase == "evaluate":
        assert ids == json.loads((out / "ids.json").read_text())
        fn = evaluate
    else:
        raise ValueError(phase)
    fn(out, ck, source, json.loads(meta.read_text()), textures(), ids)
    dump(
        out / f"{phase}-runtime.json",
        dict(
            seconds=time.monotonic() - start,
            python=sys.version,
            device="cpu",
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), sys.argv[5])
