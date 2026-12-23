"""Mars diagnostic. Only the installer and post-action verifier see native state."""

from collections import deque
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from mars import constants, engine

from experiments.mars_preflight_v1 import WORLDS, SOURCE, build, install, step, assay

ROOTS = range(2101, 2105)
DELTA = ((-1, 0), (1, 0), (0, -1), (0, 1))
ACTIONS = ("move_left", "move_right", "move_up", "move_down", "do")
GOALS = ("coal", "iron")
GRID = set(product(range(-3, 4), repeat=2))
CENTER = (0, 0)
TILES = ("grass", "coal", "iron", "tree")


def plus(p, d):
    return p[0] + d[0], p[1] + d[1]


def dist(p, t):
    return abs(p[0] - t[0]) + abs(p[1] - t[1])


def canonical(pair):
    return min(
        tuple(sorted((a * p[i], b * p[1 - i]) for p in pair))
        for i, a, b in product(range(2), (-1, 1), (-1, 1))
    )


def path(board, goal):
    """Public shortest path on grass; final direction must face the target."""
    t = board.index(goal)
    free = GRID - set(board)
    queue = deque([(CENTER, 3, [])])
    seen = set()
    while queue:
        p, f, moves = queue.popleft()
        if plus(p, DELTA[f]) == board[t]:
            return moves + [4]
        if (p, f) in seen or len(moves) >= 8:
            continue
        seen.add((p, f))
        for a, d in enumerate(DELTA):
            q = plus(p, d)
            if q in free:
                queue.append((q, a, moves + [a]))


def layouts(root):
    rng = random.Random(root)
    cells = sorted(p for p in GRID if dist(CENTER, p) >= 2)
    patterns = sorted({canonical((p, q)) for p in cells for q in cells if p != q})
    random.Random(8001).shuffle(patterns)
    pools = [
        patterns[: len(patterns) // 2],
        patterns[len(patterns) // 2 : 3 * len(patterns) // 4],
        patterns[3 * len(patterns) // 4 :],
    ]
    result = {}
    for role, count, keys in zip(
        ("support", "qualification", "evaluation"), (64, 24, 24), pools
    ):
        rows = []
        for _ in range(20000):
            pair = rng.sample(cells, 2)
            if canonical(pair) not in keys:
                continue
            walls = rng.sample(sorted(GRID - set(pair) - {CENTER}), rng.randint(3, 7))
            board = pair + sorted(walls)
            if board not in rows and all(path(board, g) for g in pair):
                rows.append(board)
            if len(rows) == count:
                break
        assert len(rows) == count
        result[role] = rows
    return result


def templates():
    assets = engine.Textures(constants.root / "assets")
    return np.stack(
        [assets.get(name, (7, 7))[:, :, :3].astype(np.float32) for name in TILES]
    )


def decode(frame, refs):
    # Mars renders textures x-major and then transposes the canvas.
    tiles = frame[:49, 7:56].reshape(7, 7, 7, 7, 3).transpose(2, 0, 3, 1, 4)
    ids = ((tiles[:, :, None] - refs) ** 2).mean(axis=(-3, -2, -1)).argmin(axis=2)
    ids[3, 3] = 0
    coords = [
        [(int(x) - 3, int(y) - 3) for x, y in np.argwhere(ids == i)] for i in (1, 2, 3)
    ]
    assert len(coords[0]) == len(coords[1]) == 1
    return sum(coords, [])


def features(board, target, p, visits):
    free = GRID - set(board)
    rows = []
    for d in DELTA:
        q = plus(p, d)
        ahead = plus(q, d)
        rows.append(
            [
                q in free,
                dist(p, target) - dist(q, target),
                dist(q, target) / 12,
                target[0] == q[0] or target[1] == q[1],
                ahead == target,
                ahead in free,
                min(2, visits.count(q)),
                dist(target, q) == 1,
                sum(plus(q, v) in free for v in DELTA) / 4,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def model(seed):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 1))


def play(env, layout, seed, skill, refs, net=None, demo=None):
    materials = dict(zip(layout, [*GOALS] + ["tree"] * (len(layout) - 2)))
    frame, start = install(env, seed, materials)
    board = decode(frame, refs)
    assert board == layout, (board, layout)
    target = board[skill]
    plan = path(board, target) if net is None else None
    p, f, visits, actions = CENTER, 3, [CENTER], []
    valid = False
    for i in range(9):
        if plus(p, DELTA[f]) == target:
            a = 4
        else:
            x = features(board, target, p, visits)
            if plan is not None:
                a = plan[i]
                if demo is not None:
                    demo.append((x, a))
            else:
                with torch.no_grad():
                    scores = net(x).flatten().masked_fill(x[:, 0] == 0, -torch.inf)
                    a = int(scores.argmax())
        # The verifier may reject a mismatch. No state is returned to the policy.
        if a == 4:
            assert tuple(env._player.pos + env._player.facing) == plus(target, (12, 12))
            valid = True
        _, end = step(env, ACTIONS[a])
        actions.append(a)
        if valid:
            break
        p, f = plus(p, DELTA[a]), a
        assert tuple(env._player.pos) == plus(p, (12, 12))
        visits.append(p)
    return dict(
        seed=seed,
        actions=actions,
        valid=valid,
        delta={k: end[k] - v for k, v in start.items() if end[k] != v},
        frame=sha256(frame.tobytes()).hexdigest(),
    )


def dump(out, filename, data):
    with (out / filename).open("x") as stream:
        json.dump(data, stream, sort_keys=True)


def train(out, boards, refs):
    env = build(WORLDS[0], out, 210000)
    rows = []
    for r in ROOTS:
        for k in range(2):
            demo = []
            net = model(10 * r + k)
            base = r * 100000 + k * 10000
            support = [
                play(env, b, base + i, k, refs, demo=demo)
                for i, b in enumerate(boards[r]["support"])
            ]
            assert all(x["valid"] for x in support)
            x = torch.stack([v for v, a in demo])
            y = torch.tensor([a for v, a in demo])
            opt = torch.optim.Adam(net.parameters(), lr=0.02)
            for _ in range(160):
                loss = nn.functional.cross_entropy(net(x).squeeze(-1), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            fn = out / f"{r}-{k}.pt"
            torch.save(net.state_dict(), fn)
            qual = [
                play(env, b, base + 1000 + i, k, refs, net)
                for i, b in enumerate(boards[r]["qualification"])
            ]
            passed = sum(x["valid"] for x in qual)
            print(r, k, passed, flush=True)
            rows.append(
                dict(
                    root=r,
                    skill=k,
                    support=support,
                    qualification=qual,
                    qualified=passed >= 18,
                    sha=sha256(fn.read_bytes()).hexdigest(),
                    loss=loss.item(),
                    updates=int(next(iter(opt.state.values()))["step"]),
                    adam=opt.defaults,
                    examples=len(y),
                )
            )
    dump(out, "train.json", rows)


def tests(out, boards, refs):
    train_rows = json.loads((out / "train.json").read_text())
    nets = {}
    for row in train_rows:
        r, k = row["root"], row["skill"]
        fn = out / f"{r}-{k}.pt"
        assert sha256(fn.read_bytes()).hexdigest() == row["sha"]
        net = model(10 * r + k)
        net.load_state_dict(torch.load(fn, weights_only=True))
        nets[r, k] = net.eval()
    rows = []
    for w, name in enumerate(WORLDS):
        env = build(name, out, 210000)
        for r in ROOTS:
            for i, b in enumerate(boards[r]["evaluation"]):
                base = r * 100000 + 30000 + 1000 * w + 10 * i
                h = assay(env, base, 0)
                options = {}
                for k in (0, 1):
                    controls = {
                        "cold": model(10 * r + k),
                        "trained": nets[r, k],
                        "transfer": nets[r, 1 - k],
                        "rule": None,
                    }
                    options[GOALS[k]] = {
                        label: play(env, b, base + 1, k, refs, controller)
                        for label, controller in controls.items()
                    }
                direct = [assay(env, base + 2 + k, k + 1) for k in (0, 1)]
                truth = assay(env, base + 4, 3)
                rows.append(
                    dict(
                        root=r,
                        world=name,
                        index=i,
                        seed=base,
                        history=h,
                        options=options,
                        direct=direct,
                        truth=truth,
                    )
                )
            print(name, r, flush=True)
    dump(out, "evaluation.json", rows)


def main(out, stage):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    t = time.monotonic()
    boards = {r: layouts(r) for r in ROOTS}
    if stage == "train":
        out.mkdir()
        dump(out, "layouts.json", boards)
        calibration = []
        for j, name in enumerate(WORLDS):
            env = build(name, out, 210000)
            calibration.extend(
                [
                    [assay(env, 400000 + 1000 * j + 4 * i + k, k) for k in range(4)]
                    for i in range(8)
                ]
            )
        dump(out, "calibration.json", calibration)
        train(out, boards, templates())
    elif stage == "evaluate":
        assert json.loads((out / "layouts.json").read_text()) == json.loads(
            json.dumps(boards)
        )
        tests(out, boards, templates())
    elif stage == "stress":
        extra = {}
        for j, name in enumerate(
            sorted(
                p.name
                for p in SOURCE.iterdir()
                if (p / "world.yaml").is_file() and p.name not in WORLDS
            )
        ):
            env = build(name, out, 210000)
            extra[name] = [
                [assay(env, 500000 + 1000 * j + 4 * i + k, k) for k in range(4)]
                for i in range(8)
            ]
        dump(out, "extra.json", extra)
    else:
        raise ValueError(stage)
    dump(
        out,
        stage + "-runtime.json",
        dict(
            cpu=True,
            torch=torch.__version__,
            numpy=np.__version__,
            python=sys.version,
            seconds=time.monotonic() - t,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
