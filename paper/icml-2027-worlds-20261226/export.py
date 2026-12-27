"""Export only anonymous, derived statistics for the paper, with fixed audit digests."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from reproduce import MINERALS, ARMS, SIZES
from native_export import native_tables
from extract_example import extract, first_actions

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
BATCHES = {
    "family": (
        "mars-access-v35-20261226-r2",
        "0957f1dbdf2ade03e1e3264477d96f5964518851232d55e9dd454da1f1e72bc9",
    ),
    "wood": (
        "mars-wood-v36-20261226",
        "e4497b149d1119cc61916e9ce83656fe775e3b09fec997247f6bada6450fe5ca",
    ),
}
PANEL = "3c2b7dd3a251215ee97b78c9c14a1d197e38171b760cc78263239e61354ff4f7"


def bound(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(path)
    return json.loads(raw)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    support = bound(
        RESULTS / BATCHES["wood"][0] / "support.json",
        "0bc2fff122848e012b26b21cfee939be015caa959eea8954fbfdbdcdf133c302",
    )
    assert support["audit"] == BATCHES["wood"][1]
    access = []
    for batch, (name, digest) in BATCHES.items():
        folder = RESULTS / name / "open"
        a = bound(folder / "audit.json", digest)
        gate = bound(folder / "gate.json", a["gate"])
        cfg = bound(folder / "design.json", gate["design"])
        assert cfg["n"] == len(a["rows"]) == SIZES[batch]
        assert tuple(cfg["arms"]) == ARMS[batch]
        for i, r in enumerate(a["rows"]):
            assert i == r["i"]
            for arm in ARMS[batch]:
                d = r["scores"][arm]
                row = r["raw"][arm]
                assert sorted(row["second"]) == d["new"]
                assert set(d["new"]) <= set(MINERALS)
                assert set(row["both"]) <= set(d["new"])
                assert len(d["new"]) == d["metrics"]["new_minerals"]
                access.append(
                    [
                        batch,
                        i,
                        arm,
                        *[int(z in d["new"]) for z in MINERALS],
                        len(row["both"]),
                        d["metrics"]["positions"],
                        d["metrics"].get("tech_try", 0),
                        d["metrics"].get("probe", 0),
                        support["rows"][i][arm]["covered"] if batch == "wood" else "",
                    ]
                )
    folder = RESULTS / BATCHES["family"][0] / "panel"
    panel = bound(folder / "summary.json", PANEL)
    assert (
        bound(folder / "design.json", panel["design"])["audit"] == BATCHES["family"][1]
    )
    labels = bound(folder / "labels.json", panel["labels"])
    preds = bound(folder / "predictions.json", panel["predictions"])
    assert len(preds) == len(labels) == 40
    reads = []
    for i, (arms, group) in enumerate(zip(preds, labels)):
        assert tuple(arms) == ARMS["family"] and len(group) == 64
        for arm, cells in arms.items():
            assert len(cells) == 16
            for j, c in enumerate(cells):
                cases = group[4 * j : 4 * j + 4]
                assert all(
                    (r["i"], r["z"], r["t"]) == (i, c["z"], c["t"]) for r in cases
                )
                reads.append(
                    [i, arm, c["z"], c["t"], c["n"], c["h"], sum(x["y"] for x in cases)]
                )
    base = RESULTS / BATCHES["wood"][0] / "open"
    wood = bound(base / "audit.json", BATCHES["wood"][1])
    gate = bound(base / "gate.json", wood["gate"])
    hashes = []
    for name, header, rows in [
        *native_tables(RESULTS, bound),
        ("first_actions.csv", *first_actions(base, gate)),
        ("example.csv", *extract(base, gate, wood)),
        (
            "access.csv",
            [
                "batch",
                "stream",
                "arm",
                *MINERALS,
                "post_only",
                "sites",
                "named_steps",
                "probe_steps",
                "conditions",
            ],
            access,
        ),
        (
            "readout.csv",
            ["stream", "arm", "mineral", "tool", "n", "h", "positive_tests"],
            reads,
        ),
    ]:
        path = HERE / name
        with path.open("w", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows([header] + rows)
        hashes.append(f"{sha256(path.read_bytes()).hexdigest()}  {name}\n")
    (HERE / "SHA256SUMS").write_text("".join(hashes))
    with ZipFile(HERE / "supplement.zip", "w", compression=ZIP_DEFLATED) as z:
        for name in (
            "access.csv",
            "readout.csv",
            "SHA256SUMS",
            "first_actions.csv",
            "example.csv",
            "native_streams.csv",
            "native_cells.csv",
            "reproduce.py",
            "figures.py",
            "SUPPLEMENT.md",
        ):
            z.write(HERE / name, name)


if __name__ == "__main__":
    main()
