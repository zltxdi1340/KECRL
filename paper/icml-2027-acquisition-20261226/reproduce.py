"""Recompute the intervention and readout results from anonymized sufficient statistics."""

from pathlib import Path
from hashlib import sha256
import csv
import numpy as np

HERE = Path(__file__).resolve().parent
MINERALS = ("stone", "coal", "iron", "diamond")
TOOLS = ("none", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe")
ARMS = {
    "family": ("full", "prep", "gather", "no_reuse", "retry"),
    "wood": ("full", "wood", "other", "no_reuse", "memory"),
}
SIZES = {"family": 40, "wood": 32}


def read(name):
    with (HERE / name).open(newline="") as file:
        return list(csv.DictReader(file))


def ci(x):
    x = np.asarray(x, dtype=float)
    assert x.ndim == 1 and len(x) and np.isfinite(x).all()
    sample = np.random.default_rng(250311).choice(x, (20000, len(x)))
    return np.array([x.mean(), *np.quantile(sample.mean(1), [0.025, 0.975])])


def coverage():
    rows = read("access.csv")
    assert [(r["batch"], int(r["stream"]), r["arm"]) for r in rows] == [
        (batch, i, a)
        for batch in ARMS
        for i in range(SIZES[batch])
        for a in ARMS[batch]
    ]
    results = {}
    for batch, arms in ARMS.items():
        totals = {}
        for arm in arms:
            data = [r for r in rows if r["batch"] == batch and r["arm"] == arm]
            m = np.array([[int(r[z]) for z in MINERALS] for r in data])
            assert np.isin(m, [0, 1]).all()
            total = totals[arm] = m.sum(1)
            strict = np.array([int(r["post_only"]) for r in data])
            assert ((0 <= strict) & (strict <= total)).all()
            print(
                batch,
                arm,
                "per mineral",
                m.sum(0),
                "total",
                total.sum(),
                "streams",
                sum(total > 0),
                "both post",
                strict.sum(),
                "sites",
                sum(int(r["sites"]) for r in data),
            )
        if batch == "wood":
            coverage_by_arm = {
                k: np.array(
                    [
                        int(r["conditions"])
                        for r in rows
                        if r["batch"] == batch and r["arm"] == k
                    ]
                )
                for k in arms
            }
            print(
                "conditions",
                {k: x.sum() for k, x in coverage_by_arm.items()},
                ci(coverage_by_arm["memory"] - coverage_by_arm["full"]),
            )
        a, p, g, b, r = [totals[k] for k in arms]
        effects = {
            "all vs off": a - b,
            arms[1] + " alone": p - b,
            arms[2] + " alone": g - b,
            "all vs " + arms[2]: a - g,
            "all vs " + arms[1]: a - p,
            "interaction": a - p - g + b,
            "all vs " + arms[-1]: a - r,
        }
        if batch == "wood":
            effects["memory vs off"] = r - b
        for k, x in effects.items():
            print(k, ci(x), "W/T/L", [(x > 0).sum(), (x == 0).sum(), (x < 0).sum()])
        results[batch] = (totals, effects)
    return results


def decode():
    records = read("readout.csv")
    assert [(int(r["stream"]), r["arm"], r["mineral"], r["tool"]) for r in records] == [
        (i, a, z, t)
        for i in range(40)
        for a in ARMS["family"]
        for z in MINERALS
        for t in TOOLS
    ]

    def array(field):
        return np.array([int(r[field]) for r in records]).reshape(40, 5, 4, 4)

    n, h, y = array("n"), array("h"), array("positive_tests")
    assert ((0 <= h) & (h <= n)).all() and np.isin(y, [0, 4]).all()
    assert np.all(y == y[0, 0]) and np.all(h * 4 == n * y)
    scores = {}
    for name in ("conditional", "pooled"):
        a, b = (
            (h, n)
            if name == "conditional"
            else (h.sum(3, keepdims=True), n.sum(3, keepdims=True))
        )
        loss = ((a + 1) / (b + 2) - y / 4) ** 2
        scores[name] = loss
        for label, view in [
            ("all", loss),
            ("bare", loss[:, :, :, :1]),
            ("held", loss[:, :, :, 1:]),
        ]:
            per_stream = view.mean((2, 3))
            print(
                name,
                label,
                "arms",
                per_stream.mean(0),
                "off minus full",
                ci(per_stream[:, 3] - per_stream[:, 0]),
            )

    def gain(name):
        loss = scores[name]
        return loss[:, 3] - loss[:, 0]

    print(
        "difference in gains", ci((gain("conditional") - gain("pooled")).mean((1, 2)))
    )
    gap = gain("conditional")
    assert np.allclose(scores["conditional"], 1 / (n + 2.0) ** 2)
    parts = []
    for label, mask in [
        ("only full", (n[:, 0] > 0) & (n[:, 3] == 0)),
        ("only off", (n[:, 0] == 0) & (n[:, 3] > 0)),
        ("both", (n[:, 0] > 0) & (n[:, 3] > 0)),
        ("neither", (n[:, 0] == 0) & (n[:, 3] == 0)),
    ]:
        parts.append((gap * mask).mean((1, 2)))
        print(label, mask.sum(), ci(parts[-1]))
    assert np.allclose(sum(parts), gap.mean((1, 2)))
    print(
        "exclusive",
        ci(parts[0] + parts[1]),
        "fraction of mean",
        np.mean(parts[0] + parts[1]) / gap.mean(),
    )
    print("mean improvement per cell", gap.mean(0))
    return n, scores, parts


def actions():
    from collections import Counter

    pairs = read("first_actions.csv")
    assert [int(r["stream"]) for r in pairs] == list(range(32))
    for row in pairs:
        assert 1260 < int(row["step"]) <= 4620
        assert (row["facing"], row["full"], row["full_source"]) == (
            "tree",
            "do",
            "tech_use",
        )
        assert (
            float(row["other_probe"])
            <= float(row["other_score"])
            < float(row["full_score"])
        )
    alt = Counter(row["other"] for row in pairs)
    print("First differing actions", alt)
    assert sum(v for k, v in alt.items() if k.startswith("move_")) == 23
    assert alt["place_furnace"] == 5 and alt["place_stone"] == 4
    events = read("example.csv")
    bystep = {(row["branch"], int(row["step"])): row for row in events}
    assert len(bystep) == len(events)
    assert all(
        bystep["full", t]["action"] == bystep["other", t]["action"]
        for t in range(1261, 1306)
    )
    assert (
        bystep["full", 1306]["action"] == "do"
        and bystep["other", 1306]["action"] == "place_furnace"
    )
    for branch in ("full", "other"):
        hits = [
            r
            for r in events
            if r["branch"] == branch
            and r["eligible"] == "1"
            and int(r["stone_after"]) > int(r["stone"])
            and r["pick"] == "1"
        ]
        print(
            branch,
            "first stone",
            hits[0]["step"],
            "lives",
            sorted({r["life"] for r in hits}),
        )


def native():
    names = (
        "default",
        "world_npc_ach",
        "world_terr_ach",
        "world_terr_npc_ach",
        "crafter",
    )
    keys = [(w, i, a) for w in names for i in range(12) for a in ARMS["wood"]]
    streams = read("native_streams.csv")
    tests = read("native_cells.csv")

    def key(row):
        return row["world"], int(row["stream"]), row["arm"]

    assert [key(r) for r in streams] == keys
    assert [(key(r), r["mineral"], r["tool"]) for r in tests] == [
        (k, z, t) for k in keys for z in MINERALS for t in TOOLS
    ]
    n, h, y = [
        np.array([int(row[k]) for row in tests]).reshape(5, 12, 5, 16)
        for k in ("n", "h", "positive_tests")
    ]
    assert (h >= 0).all() and (h <= n).all() and ((0 <= y) & (y <= 4)).all()
    assert (y == y[:, :, :1]).all()
    p = (1 + h) / (2 + n)
    loss = (y * (1 - p) ** 2 + (4 - y) * p**2).mean(3) / 4

    def field(k):
        return np.array([int(r[k]) for r in streams]).reshape(5, 12, 5)

    covered = (n > 0).sum(3)
    held = ((n > 0) & (np.arange(16) % 4 != 0)).sum(3)
    assert np.array_equal(covered, field("covered")) and np.array_equal(
        held, field("held")
    )
    counts = np.stack([field(k) for k in MINERALS], 3)
    assert np.isin(counts, [0, 1]).all()
    calls = field("wood_calls")
    assert (
        (calls >= 0).all()
        and (calls <= field("all_calls")).all()
        and not calls[:, :, 2:].any()
    )
    assert not field("all_calls")[:, :, 3:].any()
    metrics = dict(
        covered=covered,
        held=held,
        contrasts=counts.sum(3),
        brier=loss,
        wood_calls=calls,
    )
    for w, name in enumerate(names):
        print(name, "means in arm order", ARMS["wood"])
        for metric, values in metrics.items():
            print(metric, values[w].mean(0))
        print("contrasts by mineral", counts[w].sum(0))
        for u, v in [(0, 3), (0, 2), (1, 3), (4, 3), (4, 0)]:
            print(ARMS["wood"][u], "minus", ARMS["wood"][v])
            for metric, values in metrics.items():
                print(metric, ci(values[w, :, u] - values[w, :, v]))
    return names, metrics


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, path = row.split()
        assert sha256((HERE / path).read_bytes()).hexdigest() == digest
    np.set_printoptions(precision=7, suppress=True)
    coverage()
    decode()
    actions()
    native()
    from analyze_acquisition import main as acquisition

    acquisition()


if __name__ == "__main__":
    main()
