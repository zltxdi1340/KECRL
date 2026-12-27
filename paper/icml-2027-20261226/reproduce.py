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


def main():
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    for row in (HERE / "SHA256SUMS").read_text().splitlines():
        digest, path = row.split()
        assert sha256((HERE / path).read_bytes()).hexdigest() == digest
    np.set_printoptions(precision=7, suppress=True)
    coverage()
    decode()


if __name__ == "__main__":
    main()
