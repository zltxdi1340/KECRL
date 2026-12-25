"""Independent reconstruction from the released supplement only."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import gzip, json
from pathlib import Path
import numpy as np
from experiments.verify_icml_final_v29 import integrate, costs, test_family

R = Path("results/icml-v29-factorial-20261224")
LOCK = "4fbad7b6cc5feb0a87627991f3ab356836163bee2b3c4d3834b9298b239a356d"


def load(p):
    data = (R / p).read_bytes()
    return json.loads(gzip.decompress(data) if p.endswith(".gz") else data)


def check(args):
    i, row = args
    items = {}
    for d in load(f"panel/{i}-held.gz"):
        q = d["kind"], d["tile"], d["field"]
        pre, post = d["before"], d["after"]
        label = int(
            (not post["dead"] and pre["pos"] != post["pos"])
            if q[0] == "move"
            else post["inventory"][q[2]] > pre["inventory"][q[2]]
        )
        assert label == d["y"]
        items.setdefault(q, []).append(label)
    assert len(items) == 20 and all(len(v) == 4 for v in items.values())
    labels = np.array(list(items.values()))
    out = []
    for arm in ("00", "10", "01", "11"):
        ds = load(f"online/{i}-{arm}.gz")
        c = integrate(ds, items)
        p = (1 + c[:, :, 1]) / (2 + c.sum(axis=2))
        losses = np.square(p[:, :, None] - labels[None, :, :]).mean(axis=(1, 2))
        area = np.average(losses, weights=[1, 2, 2, 2, 1])
        assert abs(area - row[arm]["auc"]) < 1e-12
        assert abs(losses[-1] - row[arm]["end"]) < 1e-12
        for k, v in costs(ds).items():
            if k in row[arm]:
                assert row[arm][k] == v
        out.append(area)
    return out


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    assert sha256((R / "lock.json").read_bytes()).hexdigest() == LOCK
    receipt = load("receipt.json")
    for f, h in receipt["files"].items():
        assert sha256((R / f).read_bytes()).hexdigest() == h
    for f, h in load("lock.json")["files"].items():
        assert sha256(Path(f).read_bytes()).hexdigest() == h
    rows = load("rows.json")["rows"]
    assert receipt["steps"] == 810240 and len(rows) == 48
    with ProcessPoolExecutor(8) as pool:
        values = np.array(list(pool.map(check, enumerate(rows))))
    matrix = np.array([[1, -1, 1, -1], [1, 1, -1, -1], [2, 0, 0, -2]]) / 2
    tests = dict(zip(["practice", "use", "joint"], matrix @ values.T))
    summary = load("summary.json")
    # The main study labels costs practice/use. All supplementary contrasts are AUC.
    assert set(tests) == {"practice", "use", "joint"}
    test_family(
        {"auc_" + k: v for k, v in tests.items()},
        {
            "auc_" + k: dict(summary["tests"][k], n=len(rows), threshold=0.005)
            for k in tests
        },
    )
    for arm, metrics in summary["means"].items():
        for k, v in metrics.items():
            assert abs(v - np.mean([r[arm][k] for r in rows])) < 1e-11
    print(
        "Verified 48 paired roots, 192 streams, 3840 panel labels and 3 family-adjusted contrasts."
    )


if __name__ == "__main__":
    main()
