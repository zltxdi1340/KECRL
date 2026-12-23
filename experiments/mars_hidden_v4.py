"""Native receipts for blinded, paired streams. No selector code in this process."""

from pathlib import Path
import random
import json
import sys
import time

import numpy as np
import torch

from experiments.mars_dependency_v3 import (
    FAMILIES,
    ROOTS,
    WORLDS,
    create,
    layout,
    play,
    policies,
    reference,
    refs,
    dump,
    DIRS,
)

PHASES = {"qual": "qual", "learn": "test", "transfer": "cal"}


def design():
    keys = [0, 1] * 4
    random.Random(120047).shuffle(keys)
    result = {}
    for r, key in zip(ROOTS, keys):
        phases = {}
        for k, (role, library) in enumerate(PHASES.items()):
            rng = random.Random(8290000 + r * 10 + k)
            rows = []
            for shape in FAMILIES[library]:
                for replica, v in enumerate(
                    rng.sample([0, 1, 4, 5, 8, 9, 12, 13], 8 if k == 0 else 2)
                ):
                    # Paired rotation: local x direction rotates clockwise in screen coordinates.
                    rotated = (v // 4) * 4 + (2 if v % 4 == 0 else 3)
                    for world in range(3) if k else [replica % 3]:
                        for mask in range(4) if k else [0]:
                            axes = []
                            seed = 300000 * r + 10000 * k + 10 * len(rows)
                            for variant in (v, rotated):
                                board, sites = layout(shape, variant)
                                trees = [
                                    p for j, p in enumerate(sites) if mask & (1 << j)
                                ]
                                axes.append(dict(board=board, trees=trees, seed=seed))
                            rows.append(
                                dict(
                                    shape=shape,
                                    replica=replica,
                                    mask=mask,
                                    world=world,
                                    axes=axes,
                                )
                            )
            rng.shuffle(rows)
            # Half the pairs per shape/world/obstacle cell are shown on each axis.
            flip = {
                (tuple(s), w, m): rng.randrange(2)
                for s in FAMILIES[library]
                for w in range(3)
                for m in range(4)
            }
            for row in rows:
                row["variable_axis"] = flip[
                    tuple(row["shape"]), row["world"], row["mask"]
                ] ^ (row["replica"] % 2)
            phases[role] = rows
        result[str(r)] = dict(binding=key, phases=phases)
    return result


def collect(out, src, meta, role):
    if role not in PHASES:
        raise ValueError(role)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    ids = json.loads(json.dumps(design()))
    if role == "qual":
        out.mkdir()
        dump(out / "design.json", ids)
    else:
        assert ids == json.loads((out / "design.json").read_text())
    nets = policies(src, json.loads(meta.read_text()))
    atlas = refs()
    for w, name in enumerate(WORLDS):
        env = create(out, name)
        records = []
        for r, root in ids.items():
            for i, row in enumerate(root["phases"][role]):
                if row["world"] != w:
                    continue
                twins = []
                for axis, item in enumerate(row["axes"]):
                    a = play(env, item, "A", atlas, nets[r])
                    # Route names are blinded. Binding is invariant within each root.
                    runs = {"A": a}
                    for label, heading in [
                        ("B", root["binding"]),
                        ("C", 1 - root["binding"]),
                    ]:
                        shared = axis == heading
                        runs[label] = play(
                            env,
                            item,
                            "B" if shared else "C",
                            atlas,
                            nets[r] if shared else None,
                        )
                    twins.append(runs)
                truth = (
                    [
                        reference(env, row["axes"][0]["seed"] + 1 + j, 1, bool(j))
                        for j in range(2)
                    ]
                    if role != "qual"
                    else None
                )
                records.append(dict(r=r, i=i, twins=twins, truth=truth))
        dump(out / f"{role}-{w}.json", records)
        print(role, name, len(records), flush=True)
    dump(
        out / f"{role}-runtime.json",
        dict(
            seconds=time.monotonic() - start,
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable receipt checks")
    collect(*map(Path, sys.argv[1:4]), sys.argv[4])
