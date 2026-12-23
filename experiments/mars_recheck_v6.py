"""New practice, qualification and paired native records for selective rechecking."""

from hashlib import sha256
from pathlib import Path
import json, random, sys, time
import numpy as np
import torch
from experiments.mars_evolve_v5 import (
    ROOTS,
    WORLD,
    ZERO,
    ACTIONS,
    OPTIONS,
    DIRS,
    setup,
    step,
    install,
    decode,
    atlas,
    create,
    policies,
    train,
    sample_action,
    front,
    search,
    chooser,
    policy_state,
    add,
    dump,
)


def design():
    ids = {}
    rng = random.Random(621900)
    for j, root in enumerate(ROOTS):
        bit = rng.randrange(2)
        for repeat in range(2):
            n = 2 * j + repeat
            base = 930000000 + n * 100000
            order = random.Random(base + 9000)
            rows = []
            for b in range(36):
                cells = [
                    (case, wood)
                    for case in ("base", "front_wall", "side_wall")
                    for wood in (0, 1)
                ]
                order.shuffle(cells)
                for case, wood in cells:
                    item = setup(
                        base + 1000 + len(rows), b % 2 + 4 * (b // 2 % 2), case
                    )
                    item.update(mine=False, given=wood)
                    rows.append(item)
            ids[str(5111 + n)] = dict(
                root=str(root),
                bit=bit ^ repeat,
                train=[
                    setup(base + i, i, "base" if i // 8 % 2 else "no_source")
                    for i in range(64)
                ],
                qual=[
                    setup(base + 100 + i, i % 2 + 4 * (i // 2 % 2), "base")
                    for i in range(24)
                ],
                check=[setup(base + 200 + i, i, "no_source") for i in range(32)],
                flow=rows,
            )
    return json.loads(json.dumps(ids))


def play(env, refs, item, net, route, mode, q):
    s, t, f = map(tuple, item["board"])
    tiles = {s: "sand", t: "table", f: "furnace"}
    tiles.update({tuple(p): "tree" for p in item["trees"]})
    install(env, item["seed"], tiles)
    env._player.inventory.update(stone=1, wood=item["given"])
    frame = env._obs()
    vis = decode(frame, refs)
    board = tuple(vis[k][0] for k in ("sand", "table", "furnace"))
    walls = set(vis["tree"])
    assert (
        board == (s, t, f)
        and walls == set(map(tuple, item["trees"]))
        and not vis["stone"]
    )
    assert len(walls) == ("base", "front_wall", "side_wall").index(item["case"])
    inv = env._player.inventory.copy()
    p, facing = ZERO, 3
    rec = dict(
        actions=[],
        inventory=[],
        initial=sha256(frame.tobytes()).hexdigest(),
        success=False,
    )

    def act(a):
        nonlocal frame, inv, p, facing
        assert len(rec["actions"]) < 9
        frame, inv = step(env, a)
        rec["actions"].append(a)
        rec["inventory"].append(
            [int(inv[k]) for k in ("wood", "stone", "wood_pickaxe", "sapling")]
        )
        if a in ACTIONS[:4]:
            facing = ACTIONS.index(a)
            p = add(p, DIRS[facing])
            assert tuple(env._player.pos) == add(p, (12, 12))

    if not inv["wood"]:
        if mode == "one":
            act("place_stone")
            act("do")
        elif mode == "trained":
            for _ in range(4):
                act(OPTIONS[chooser(q, policy_state(frame, inv, refs))])
                if inv["wood"]:
                    break
        else:
            assert mode == "old"
    if not inv["wood"]:
        return rec
    act("make_wood_pickaxe")
    assert inv["wood_pickaxe"]
    if route == "C":
        seq = search(
            board[0], ZERO, tuple(sorted(walls | set(board) | {front(board)})), "C"
        )
        if not seq or len(seq) - 1 + len(rec["actions"]) > 9:
            return rec
        assert seq[0] == 4
        seq = iter(seq[1:])
    while len(rec["actions"]) < 9:
        k = next(seq) if route == "C" else sample_action(net, board, walls, p, facing)
        act(ACTIONS[k])
        if k == 5:
            if add(p, DIRS[facing]) == board[0]:
                assert tuple(env._player.pos + env._player.facing) == add(s, (12, 12))
                assert inv["sapling"] == 1
                rec["success"] = True
            break
        if k == 4:
            break
    return rec


def main(stage, out, ck, source, meta):
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    ids = design()
    nets = policies(source, json.loads(meta.read_text()))
    refs = atlas()
    if stage == "train":
        out.mkdir()
        ck.mkdir()
        dump(out / "ids.json", ids)
        data = train(
            create(out, WORLD),
            refs,
            ids,
            {k: nets[v["root"]] for k, v in ids.items()},
            ck,
        )
        dump(out / "train.json", data)
    else:
        assert stage == "flow" and ids == json.loads((out / "ids.json").read_text())
        data = json.loads((out / "train.json").read_text())
        env = create(out, WORLD)
        for k, roles in ids.items():
            d = data[k]
            assert all(
                sum(r["success"] for r in group) >= 18 for group in d["qual"].values()
            )
            assert d["approved"] == (
                sum(r["reason"] == "wood" for r in d["check"]) >= 16
            )
            path = ck / f"{k}-64.json"
            assert sha256(path.read_bytes()).hexdigest() == d["saves"]["64"]
            q = json.loads(path.read_text())
            records = []
            for j, item in enumerate(roles["flow"]):
                modes = ["one"]
                if not item["given"]:
                    modes += ["old"]
                    if j >= 72 and d["approved"]:
                        modes += ["trained"]
                cell = {
                    route
                    + "_"
                    + m: play(env, refs, item, nets[roles["root"]], route, m, q)
                    for route in ("B", "C")
                    for m in modes
                }
                assert len({x["initial"] for x in cell.values()}) == 1
                records.append(cell)
            dump(out / f"flow-{k}.json", records)
            print(k, len(records), flush=True)
    dump(
        out / f"{stage}-runtime.json",
        dict(
            seconds=time.monotonic() - start,
            device="cpu",
            torch=torch.__version__,
            numpy=np.__version__,
            python=sys.version,
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(sys.argv[1], *map(Path, sys.argv[2:]))
