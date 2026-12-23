"""Post hoc return-path diagnostic. Re-use weights, no additional optimization."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch
from experiments.mars_sand_v1 import (
    ROOTS,
    WORLDS,
    ACTIONS,
    BLOCKS,
    DIRS,
    ZERO,
    add,
    adjacent,
    boards,
    build,
    dump,
    features,
    logits,
    model,
    perceive,
    reset,
    step,
    textures,
)
from experiments.mars_sand_analysis_v1 import (
    audit,
    estimate,
    policy,
    qualify,
    replay,
    HORIZONS,
    PRICES,
)


def run(env, seed, layout, refs, craft_net, finish_net, original):
    rgb, inv = reset(env, seed, dict(zip(layout, BLOCKS[1:])))
    board = perceive(rgb, refs)
    assert board == layout and sha256(rgb.tobytes()).hexdigest() == original["frame"]
    p, f = ZERO, 3
    actions, inventory, back = [], [], []
    reason = "timeout"
    for i in range(9):
        needs = not inv["wood_pickaxe"]
        if back:
            a = back.pop()
        else:
            x = features(board, p, f, needs)
            with torch.no_grad():
                a = int(logits(craft_net if needs else finish_net, x).argmax())
            assert x[a, 0]
        if needs:
            assert a == original["actions"][i]
        _, inv = step(env, ACTIONS[a])
        inventory.append([int(inv[n]) for n in ("wood", "wood_pickaxe", "sapling")])
        if a == 4 and needs:
            back = [v ^ 1 for v in actions]
        actions.append(a)
        if a < 4:
            p, f = add(p, DIRS[a]), a
            assert tuple(env._player.pos) == add(p, (12, 12))
        elif a == 4:
            if not needs or not adjacent(p, board) or not inv["wood_pickaxe"]:
                reason = "invalid_craft"
                break
        else:
            if add(p, DIRS[f]) != board[0]:
                reason = "miss"
            elif not inv["wood_pickaxe"]:
                reason = "wrong_condition"
            else:
                assert tuple(env._player.pos + env._player.facing) == add(
                    board[0], (12, 12)
                )
                reason = "valid"
            break
    row = dict(
        seed=seed,
        actions=actions,
        inventory=inventory,
        reason=reason,
        y=int(inv["sapling"]) if reason == "valid" else None,
        frame=original["frame"],
    )
    audit([list(p) for p in layout], 1, row)
    return row


def main(src, ck, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir()
    load = lambda s: json.loads((src / (s + ".json")).read_text())
    training = load("train")
    cases = load("cases")
    table = load("calibration")
    nets = {}
    refs = textures()
    for row in training:
        r, k = row["root"], row["arm"]
        fn = ck / f"{r}-{k}.pt"
        assert sha256(fn.read_bytes()).hexdigest() == row["sha"]
        net = model(r)
        net.load_state_dict(torch.load(fn, weights_only=True))
        nets[r, k] = net.eval()
    for k, tag in [(1, "returnB"), (0, "returnA")]:
        train = deepcopy(training)
        data = deepcopy(cases)
        env = build(WORLDS[-1], out, 101)
        for t in train:
            if t["arm"] == 1:
                r = t["root"]
                t["qualification"] = [
                    run(env, q["seed"], b, refs, nets[r, 1], nets[r, k], q)
                    for q, b in zip(t["qualification"], boards("qualification"))
                ]
                t["hits"] = sum(row["y"] is not None for row in t["qualification"])
                t["passed"] = t["hits"] >= 18
        q = qualify(train, load("layouts"))
        dump(
            out / (tag + "-qual.json"),
            [row["qualification"] for row in train if row["arm"] == 1],
        )
        for j, name in enumerate(WORLDS):
            env = build(name, out, 101)
            for c in data:
                if c["world"] != j:
                    continue
                r = c["root"]
                rec = run(
                    env,
                    c["seed"],
                    boards("stream")[c["board"]],
                    refs,
                    nets[r, 1],
                    nets[r, k],
                    c["runs"]["B"],
                )
                assert rec["y"] in (None, c["truth"][1])
                c["runs"]["B"] = rec
        dump(out / (tag + "-runs.json"), [c["runs"]["B"] for c in data])
        estimates = {}
        for price in PRICES:
            for r in ROOTS:
                decision = policy(table, price, *estimate(q, r))
                stream = [c for c in data if c["root"] == r]
                for h in HORIZONS:
                    for method in ("plan", "screen", "pair", "warm", "B"):
                        stats, _ = replay(method, stream[:h], table, q, decision, price)
                        estimates.setdefault(f"{price}/{h}/{method}", []).append(stats)
        dump(out / (tag + "-metrics.json"), estimates)
        print(
            tag,
            sum(q[r, 1]["hits"] for r in ROOTS),
            sum(c["runs"]["B"]["y"] is not None for c in data),
            flush=True,
        )


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
