"""Paired CPU development check on archived practice snapshots, without updates."""

import json
import sys
import time
from hashlib import sha256
from pathlib import Path
from statistics import mean

from experiments.mars_evolve_v5 import WORLD, SAVES, atlas, create, run, setup, dump
from experiments.mars_evolve_analysis_v5 import read
import numpy as np
import torch


def summarize(data):
    rates = {}
    past = {}
    for k, row in data.items():
        rates[k] = [
            sum(r["reason"] == "wood" for r in stage) / len(stage)
            for stage in row["records"]
        ]
        past[k] = [sum(len(x["actions"]) for x in row["training"][:s]) for s in SAVES]
    predictions = {}
    for k, v in data.items():
        other = [rates[o] for o, w in data.items() if v["group"] != w["group"]]
        assert len(other) == 14
        predictions[k] = [mean(a) for a in zip(*other)]
    return dict(
        rates=rates,
        training_steps=past,
        predictions=predictions,
        mean_rate=list(map(mean, zip(*rates.values()))),
        mean_steps=list(map(mean, zip(*past.values()))),
        mae=[
            mean(abs(rates[k][i] - predictions[k][i]) for k in data) for i in range(4)
        ],
        persist_mae=[mean(abs(x[i] - x[0]) for x in rates.values()) for i in range(4)],
        changes=[
            dict(
                up=sum(v[i] > v[i - 1] for v in rates.values()),
                down=sum(v[i] < v[i - 1] for v in rates.values()),
            )
            for i in range(1, 4)
        ],
        steps=sum(
            len(r["actions"])
            for row in data.values()
            for stage in row["records"]
            for r in stage
        ),
    )


def main(dev, ck, out):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ids = read(dev / "ids.json")
    tr = read(dev / "train.json")
    assert set(ids) == set(tr) == {str(i) for i in range(5111, 5127)}
    assert SAVES == (0, 4, 16, 64)
    out.mkdir()
    refs = atlas()
    env = create(out, WORLD)
    data = {}
    for j, k in enumerate(sorted(ids)):
        items = [setup(991000000 + j * 1000 + i, i, "no_source") for i in range(16)]
        entry = dict(
            group=ids[k]["root"],
            seeds=[x["seed"] for x in items],
            records=[],
            training=tr[k]["training"],
        )
        for b in SAVES:
            path = ck / f"{k}-{b}.json"
            assert sha256(path.read_bytes()).hexdigest() == tr[k]["saves"][str(b)]
            q = read(path)
            rows = [run(env, refs, item, "check", q=q) for item in items]
            assert read(path) == q
            for r in rows:
                assert 1 <= len(r["actions"]) <= 4
                assert (r["reason"] == "wood") == bool(r["inventory"][-1][0])
            entry["records"].append(rows)
        data[k] = entry
    summary = summarize(data)
    for row in data.values():
        row.pop("training")
    dump(out / "records.json", data)
    dump(out / "summary.json", summary)
    dump(
        out / "run.json",
        dict(
            seconds=time.monotonic() - start,
            world=WORLD,
            device="cpu",
            python=sys.version,
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    print({k: v for k, v in summary.items() if not isinstance(v, dict)})


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main(*map(Path, sys.argv[1:]))
