"""Read-only cross-check of the pre-specified 24 endpoints after publication.

No project imports. Reintegrate the audited evidence records and primitive costs
and independently reconstruct the paired tests. This never releases a stage.
"""

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path("results/kecrl-icml-final-v29-20261224")


def read(name):
    data = (ROOT / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def integrate(docs, items):
    counts = np.zeros((5, len(items), 2), dtype=int)
    index = {q: i for i, q in enumerate(items)}
    for doc in docs:
        for t, a, z, f, y, _, _ in doc["evidence"]:
            key = (a, z, f)
            if key in index:
                assert 0 < t <= 4200 and y in (0, 1)
                counts[(t + 1049) // 1050, index[key], y] += 1
    return counts.cumsum(axis=0)


def costs(docs):
    paid = Counter()
    fatal = set()
    deaths = repeat = 0
    for doc in docs:
        obs = doc["initial"]
        for record in doc["records"]:
            kind = record["d"]["kind"]
            for e in record["events"]:
                paid[kind] += 1
                if e["after"]["dead"]:
                    deaths += 1
                    if e["request"].startswith("move_"):
                        material = obs["near"][e["request"][5:]]
                        if material not in ("edge", "occupied"):
                            repeat += int(material in fatal and kind == "walk")
                            fatal.add(material)
                obs = e["after"]
    assert sum(paid.values()) == 4200
    return {
        **paid,
        "development": paid["practice"] + paid["check"],
        "deaths": deaths,
        "repeat_walk_died": repeat,
        "reuse": paid["reuse"],
    }


def root(task):
    i, row = task
    labels = defaultdict(list)
    for case in read(f"panel/{i}-panel-held.gz"):
        a, z, f = case["kind"], case["tile"], case["field"]
        pre, post = case["before"], case["after"]
        assert pre["near"][pre["facing"]] == z
        val = (
            post["pos"] != pre["pos"] and not post["dead"]
            if a == "move"
            else post["inventory"][f] > pre["inventory"][f]
        )
        assert int(val) == case["y"]
        labels[a, z, f].append(int(val))
    assert len(labels) == 20 and all(len(v) == 4 for v in labels.values())
    y = np.array(list(labels.values())).mean(axis=1)

    def area(c):
        p = (1 + c[:, :, 1]) / (2 + c.sum(axis=2))
        loss = p * p + y * (1 - 2 * p)
        return np.average(loss, axis=0, weights=[1, 2, 2, 2, 1])

    prior = integrate(read(f"donor/{i}-cold-full.gz"), labels)[-1]
    n = prior.sum(axis=1)
    rate = (prior[:, 1] + 1) / (n + 2)
    sparse = (n == 1) | (n == 2)
    weak = (n < 3) | ((rate > 0.2) & (rate < 0.8))
    for key, d in row.items():
        arm, mode = key.split("_", 1)
        docs = read(f"target/{i}-{arm}-{mode}.gz")
        new = integrate(docs, labels)
        both = area(new + prior)
        fresh = area(new).mean()
        actual = dict(
            common=both.mean(),
            live=both.mean() if "K" in arm else fresh,
            fresh=fresh,
            **costs(docs),
        )
        for label, subset in (("weak", weak), ("sparse", sparse)):
            if subset.any():
                actual[label] = both[subset].mean()
            else:
                assert d[label] is None
        for field, value in actual.items():
            assert abs(value - d[field]) < 1e-12, (i, key, field, value, d[field])
    return len(row)


def effects(rows):
    def col(name, k="live"):
        return np.array([d[name][k] for d in rows], dtype=float)

    def cold(m):
        return col("cold_" + m)

    def factor(k, skills=False):
        empty, s, k1, both = [
            col(name + "_full", k) for name in ("cold", "S", "K", "KS")
        ]
        return (empty - both + (k1 - s if skills else s - k1)) / 2

    def pooled(m, k):
        return (col("K_" + m, k) + col("KS_" + m, k)) / 2

    def change(a, b, k):
        return pooled(a, k) - pooled(b, k)

    def vs_full(names):
        return {m: cold(m) - cold("full") for m in names.split()}

    return dict(
        competitors=vs_full(
            "reuse count_base count_joint eer information ees budget progress"
        ),
        transfer=dict(
            knowledge=factor("live"),
            skill=factor("live", True),
            practice=factor("development", True),
            online=factor("common"),
            weak=factor("weak"),
            use=col("S_full", "reuse") - col("KS_full", "reuse"),
        ),
        mechanism=dict(
            risk=change("legacy", "risk", "repeat_walk_died"),
            recheck=change("risk", "full", "sparse"),
            total_deaths=change("legacy", "full", "deaths"),
            total_error=change("legacy", "full", "common"),
            count_skill=cold("count_base") - cold("count_joint"),
            **vs_full("brier no_use no_gain no_cost fixed"),
        ),
    )


def test_family(group, record):
    assert group.keys() == record.keys()
    ps = {}
    for name, x in group.items():
        v = record[name]
        x = x[np.isfinite(x)]
        assert len(x) == v["n"]
        if not len(x):
            assert not v["passed"] and v["p"] == 1
            ps[name] = 1.0
            continue
        assert (
            np.count_nonzero(x > 1e-12) == v["wins"]
            and np.count_nonzero(abs(x) <= 1e-12) == v["ties"]
        )
        ids = np.random.default_rng(250311).integers(len(x), size=(20000, len(x)))
        bounds = np.percentile(x[ids].mean(axis=1), [2.5, 97.5])
        np.testing.assert_allclose(
            [x.mean(), *bounds], [v["mean"], v["lo"], v["hi"]], atol=1e-12, rtol=0
        )
        if len(x) <= 16:
            masks = (np.arange(1 << len(x))[:, None] >> np.arange(len(x))) & 1
            p = np.mean((masks * x).sum(axis=1) <= 5e-13)
        else:
            rng = np.random.default_rng(250310)
            num = 1
            for _ in range(50):
                negative = 1 - rng.integers(2, size=(2000, len(x)), dtype=np.int8)
                num += np.count_nonzero((negative * x).sum(axis=1) <= 5e-13)
            p = num / 100001
        assert abs(p - v["p"]) < 1e-12
        ps[name] = p
    adjusted = 0
    for rank, k in enumerate(sorted(ps, key=ps.get)):
        adjusted = min(1, max(adjusted, ps[k] * (len(ps) - rank)))
        v = record[k]
        floor = 0 if k in ("use", "practice", "risk", "total_deaths") else 0.005
        assert abs(adjusted - v["holm"]) < 1e-12 and floor == v["threshold"]
        assert v["passed"] == (
            len(group[k][np.isfinite(group[k])]) >= 32
            and adjusted < 0.05
            and v["lo"] > 0
            and v["mean"] >= floor
        )


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    receipt = read("receipt.json")
    assert receipt["steps"] == 5918720
    for f, h in receipt["files"].items():
        assert sha256((ROOT / f).read_bytes()).hexdigest() == h
    rows = read("roots.json")["rows"]
    assert len(rows) == 64 and all(len(row) == 21 for row in rows)
    with ProcessPoolExecutor(12) as pool:
        assert sum(pool.map(root, enumerate(rows))) == 1344
    summary = read("summary.json")
    for family, group in effects(rows).items():
        test_family(group, summary["tests"][family])
    assert summary["overall"] == all(
        v["passed"] for v in summary["tests"]["competitors"].values()
    )
    print(
        "Verified 64 paired roots, 1344 runs, 5120 panel labels, 24 contrasts and 3 Holm families."
    )


if __name__ == "__main__":
    main()
