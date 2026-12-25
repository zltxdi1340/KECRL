"""Development-only decomposition at the original fixed checkpoints."""

from collections import Counter, defaultdict
from statistics import mean
from concurrent.futures import ProcessPoolExecutor
from experiments.icml_v30_dev import N, read, OUT, publish, MODES
from experiments.stats_icml_v30_dev import events


def parts(ds, pan):
    obs = defaultdict(list)
    for x in pan:
        obs[x["kind"], x["tile"], x["field"]].append(x["y"])
    ev = events(ds)
    c = Counter()
    for k, ys in obs.items():
        for t, w in zip(range(0, 4201, 1050), [1, 2, 2, 2, 1]):
            hits = [x[4] for x in ev if x[0] <= t and tuple(x[1:4]) == k]
            pred = (1 + sum(hits)) / (2 + len(hits))
            c["/".join(k[:2])] += w * mean((pred - y) ** 2 for y in ys) / 160
    return c


def row(i):
    panel = read(i, "panel")
    return {m: parts(read(i, m), panel) for m in MODES}


if __name__ == "__main__":
    with ProcessPoolExecutor(12) as pool:
        rows = list(pool.map(row, range(N)))
    publish(
        OUT / "questions.json",
        {k: {m: mean(r[m][k] for r in rows) for m in MODES} for k in rows[0]["u"]},
    )
