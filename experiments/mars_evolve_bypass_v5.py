"""Post-panel controlled removal of direct harvesting or crafting on an intact board."""

import json
import sys
import time
from pathlib import Path
from hashlib import sha256
import torch
from experiments.mars_evolve_v5 import (
    WORLD,
    OPTIONS,
    SAVES,
    ACTIONS,
    DIRS,
    ZERO,
    add,
    front,
    identity,
    step,
    create,
    atlas,
    install,
    policies,
    dump,
    setup,
    run,
    decode,
    sample_action,
    search,
    policy_state,
    chooser,
)


def probe(env, refs, item, net, q, mode):
    s, t, f = map(tuple, item["board"])
    install(env, item["seed"], {s: "sand", t: "table", f: "furnace", (0, 1): "stone"})
    env._player.inventory["stone"] = int(mode != "empty")
    rgb = env._obs()
    v = decode(rgb, refs)
    board = tuple(v[k][0] for k in ("sand", "table", "furnace"))
    assert board == (s, t, f) and v["stone"] == [(0, 1)]
    bypass = mode not in ("skip_F_old", "skip_F_C", "skip_F_q64")
    rec = dict(
        actions=[],
        inventory=[],
        initial=sha256(rgb.tobytes()).hexdigest(),
        success=False,
        contact=False,
    )
    inv = env._player.inventory.copy()
    p, face = ZERO, 3

    def act(a):
        nonlocal rgb, inv, p, face
        assert len(rec["actions"]) < 9
        rec["actions"].append(a)
        rgb, inv = step(env, a)
        if a in ACTIONS[:4]:
            face = ACTIONS.index(a)
            p = add(p, DIRS[face])
        assert tuple(env._player.pos) == add(p, (12, 12))
        if bypass:
            assert env._world[12, 13][0] == "stone"
        rec["inventory"].append(
            [int(inv[k]) for k in ("wood", "stone", "wood_pickaxe", "sapling")]
        )

    if bypass:
        if mode in ("old", "C"):
            return rec
        act("move_up")
        limit = min(4, 9 - 3 - abs(board[0][0]))
    else:
        act("do")
        limit = 4 if mode == "skip_F_q64" else 0
    for _ in range(limit):
        if inv["wood"]:
            break
        state = policy_state(rgb, inv, refs)
        if mode == "manual":
            a = 1 if state // 2 == 2 else 2
        else:
            a = chooser(q, state, ablate=mode == "no_place")
        act(OPTIONS[a])
    if not inv["wood"]:
        return rec
    if bypass:
        act("move_down")
        act("make_wood_pickaxe")
    assert bool(inv["wood_pickaxe"]) == bypass
    if mode == "skip_F_C":
        seq = iter(search(s, ZERO, tuple(sorted(set(board) | {front(board)})), "C")[1:])
    while len(rec["actions"]) < 9:
        a = (
            next(seq)
            if mode == "skip_F_C"
            else sample_action(net, board, set(), p, face)
        )
        assert a != 4
        act(ACTIONS[a])
        if a == 5:
            assert tuple(env._player.pos + env._player.facing) == add(s, (12, 12))
            rec["contact"] = True
            rec["success"] = bool(inv["sapling"])
            break
    return rec


def main(data, ck, src, meta, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    out.mkdir()
    env = create(out, WORLD)
    refs = atlas()
    tr = json.loads((data / "train.json").read_text())
    nets = policies(src, json.loads(meta.read_text()))
    ids = identity()
    assert ids == json.loads((data / "ids.json").read_text())
    for r, roles in ids.items():
        qs = {}
        for i in SAVES:
            file = ck / f"{r}-{i}.json"
            assert sha256(file.read_bytes()).hexdigest() == tr[r]["saves"][str(i)]
            qs[f"q{i}"] = json.loads(file.read_text())
        rows = []
        for i in range(24):
            item = setup(roles["train"][0]["seed"] + 21000 + i, i, "base")
            cell = {
                m: run(env, refs, item, m, None if m == "C" else nets[r], q=qs["q64"])
                for m in ("old", "C", "q64")
            }
            for m in (
                "old",
                "C",
                *qs,
                "no_place",
                "manual",
                "empty",
                "skip_F_old",
                "skip_F_C",
                "skip_F_q64",
            ):
                rec = probe(env, refs, item, nets[r], qs.get(m, qs["q64"]), m)
                if m != "empty":
                    assert rec["initial"] == cell["old"]["initial"]
                cell[m if m.startswith("skip_F") else "skip_M_" + m] = rec
            rows.append(dict(item=item, results=cell))
        dump(out / f"{r}.json", rows)
        print(r, flush=True)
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
    main(*map(Path, sys.argv[1:]))
