"""Post-hoc competition with a stable slower alternative. No changes to primary streams."""

from pathlib import Path
import json
import sys
import time
from hashlib import sha256
from collections import Counter, defaultdict
import torch
from experiments.mars_evolve_v5 import (
    setup,
    install,
    atlas,
    create,
    policies,
    step,
    decode,
    identity,
    run,
    front,
    search,
    dump,
    ACTIONS,
    WORLD,
    ZERO,
    add,
)
from experiments.mars_evolve_analysis_v5 import read, audit, scores
from experiments.mars_evolve_choice_v5 import POLICIES, replay


def side(env, item, refs):
    s, t, f = map(tuple, item["board"])
    install(env, item["seed"], {s: "sand", t: "table", f: "furnace"})
    env._player.inventory["stone"] = 1
    rgb = env._obs()
    vis = decode(rgb, refs)
    board = tuple(vis[k][0] for k in ("sand", "table", "furnace"))
    assert board == (s, t, f) and not vis["stone"]
    seq = search(s, ZERO, tuple(sorted(set(board) | {front(board)})), "C")
    assert len(seq) == 7 and seq[0] == 4
    rec = dict(
        actions=[],
        inventory=[],
        initial=sha256(rgb.tobytes()).hexdigest(),
        first=None,
        first_wood=0,
        success=False,
    )
    for a in ["place_stone", "do", *(ACTIONS[i] for i in seq)]:
        rec["actions"].append(a)
        _, inv = step(env, a)
        rec["inventory"].append(
            [int(inv[k]) for k in ("wood", "stone", "wood_pickaxe", "sapling")]
        )
        if len(rec["actions"]) == 2 and not inv["wood"]:
            return rec
    assert tuple(env._player.pos + env._player.facing) == add(s, (12, 12))
    rec["success"] = bool(inv["wood_pickaxe"] and inv["sapling"])
    return rec


def generate(dev, ck, src, meta, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir()
    env = create(out, WORLD)
    refs = atlas()
    nets = policies(src, read(meta))
    tr = read(dev / "train.json")
    assert identity() == read(dev / "ids.json")
    for r, roles in identity().items():
        file = ck / f"{r}-64.json"
        assert sha256(file.read_bytes()).hexdigest() == tr[r]["saves"]["64"]
        q = read(file)
        rows = []
        for j in range(192):
            item = setup(
                roles["train"][0]["seed"] + 31000 + j,
                4 * (j // 2 % 2) + j % 2,
                "no_source",
            )
            active = j >= 96 and tr[r]["approved"]
            rows.append(
                dict(
                    item=item,
                    A=run(env, refs, item, "A", nets[r]),
                    C=side(env, item, refs),
                    old=run(env, refs, item, "old", nets[r]),
                    B=run(env, refs, item, "q64" if active else "old", nets[r], q=q),
                )
            )
        dump(out / f"{r}.json", rows)
    dump(
        out / "runtime.json",
        dict(
            seconds=time.monotonic() - start,
            device="cpu",
            torch=torch.__version__,
            python=sys.version,
        ),
    )


def analyze(out):
    agg = defaultdict(Counter)
    traces = {}
    for r, roles in identity().items():
        rows = read(out / f"{r}.json")
        assert len(rows) == 192
        traces[r] = {}
        for j, row in enumerate(rows):
            assert row["item"]["seed"] == roles["train"][0]["seed"] + 31000 + j
            assert row["A"]["success"] and not row["old"]["success"]
            assert len({row[k]["initial"] for k in ("A", "B", "C", "old")}) == 1
            for key in ("A", "B", "C", "old"):
                audit(row[key], row["item"], key == "A")
                agg["physical"]["steps"] += len(row[key]["actions"])
            for key in ("B", "C"):
                agg["possible"][key + ("pre" if j < 96 else "post")] += int(
                    row[key]["success"]
                )
        for condition, items in [
            ("shift", rows),
            ("stable", [dict(row, B=row["old"]) for row in rows]),
        ]:
            for name in POLICIES:
                key = condition + "_" + name
                main = replay(items, roles["binding"], name, 820000 + int(r))
                traces[r][key] = main
                agg[key].update(scores(main))
                for block in range(4):
                    part = main[96 + block * 24 : 120 + block * 24]
                    agg[key][f"B{block}"] += sum(t["route"] == "B" for t in part)
                    agg[key][f"Y{block}"] += sum(t["y"] for t in part)
                if name in POLICIES[2:]:
                    for i in range(100):
                        z = replay(
                            items, roles["binding"], name, 830000 + int(r) + 100 * i
                        )
                        agg[key]["post100"] += sum(t["y"] for t in z[96:])
                        agg[key]["total100"] += sum(t["y"] for t in z)
    return agg, traces


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if len(sys.argv) == 6:
        generate(*map(Path, sys.argv[1:]))
    out = Path(sys.argv[-1])
    for fn, val in zip(("summary", "history"), analyze(out)):
        path = out / f"{fn}.json"
        if len(sys.argv) == 6:
            dump(path, val)
        else:
            assert read(path) == val
