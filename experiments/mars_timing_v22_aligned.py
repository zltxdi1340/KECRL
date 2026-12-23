"""Additional always-defer arm with the same proposal RNG as the learned gate."""

import json, sys, time, os
from copy import deepcopy
from pathlib import Path
from hashlib import sha256
from experiments.mars_timing_v22 import (
    episode,
    seeds,
    Timing,
    Memory,
    TRAIN,
    LIVES,
    LIMIT,
)


def restore(root, i):
    m = Memory()
    for j in range(TRAIN):
        d = json.loads(
            (root / "run" / str(i) / f"{j}-trial" / "trace.json").read_bytes()
        )
        assert m.digest() == d["begin"] and d["seeds"] == list(seeds(i, j))
        _, _, ps, coin = seeds(i, j)
        agent = Timing(m, j, ps, d["actions"], "trial", [], coin, LIMIT)
        o = d["initial"]
        agent.start(o)
        for r in d["records"]:
            assert agent.choose(o) == r["d"]
            assert agent.learn(o, r["d"], r["events"]) == r["result"]
            o = r["events"][-1]
        assert (
            m.digest() == d["end"]
            and agent.finish(d["initial"], d["records"]) == d["gates"]
        )
    return m


def run(root, i, mode):
    assert __debug__ and os.environ["PYTHONHASHSEED"] == "0"
    assert mode in ("aligned", "repeat")
    start = time.monotonic()
    cpu = time.process_time()
    m = restore(root, i)
    dest = root / mode / str(i)
    dest.mkdir()
    for j in range(TRAIN, LIVES):
        folder = dest / str(j)
        trace, _ = episode(folder, i, j, "pooled", deepcopy(m), [])
        assert all(not g["now"] and g["values"] == [None, None] for g in trace["gates"])
        trace.update(arm="aligned", version="v22.1")
        raw = json.dumps(trace, allow_nan=False, separators=(",", ":")).encode()
        if mode == "aligned":
            with (folder / "trace.json").open("xb") as f:
                f.write(raw)
        else:
            base = root / "aligned" / str(i) / str(j)
            assert (base / "trace.json").read_bytes() == raw
            assert (
                sha256((base / "world.yaml").read_bytes()).hexdigest()
                == trace["config"]
            )
        print("SYNC", i, j, trace["steps"], sha256(raw).hexdigest(), flush=True)
    print("COST", i, time.process_time() - cpu, time.monotonic() - start, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[3]), sys.argv[2])
