"""Additional archive checks, independent of policy and score computation."""

from collections import Counter, defaultdict
from pathlib import Path
import sys
from experiments.mars_transfer_v26 import (
    ROOT,
    ARMS,
    STAGES,
    digest,
    base,
    load,
    publish,
    artifacts,
)
from src.algorithms.mars_ab_v23 import shift


def verify_donor(i):
    # Reconstruct the rest of Knowledge directly from recorded observations.
    ds = artifacts("donor", i, "cold")
    b = load(base("donor", i, "cold").with_suffix(".json"))["bank"]
    vocab = set()
    walk = {}
    beyond = defaultdict(Counter)
    for d in ds:
        seen = set()
        o = d["initial"]
        for r in d["records"]:
            vocab.update(set(o["near"].values()) - {"edge", "occupied"})
            seen.add(tuple(o["pos"]))
            seen.update(shift(o["pos"], k) for k in o["near"])
            for event in r["events"]:
                req = event["request"]
                z = event["after"]
                if req.startswith("move_") and not z["dead"]:
                    tile = o["near"][req[5:]]
                    if tile not in ("edge", "occupied"):
                        walk[tile] = o["pos"] != z["pos"]
                o = z
            if r["result"].get("success"):
                for k, tile in o["near"].items():
                    dst = shift(o["pos"], k)
                    if dst not in seen and tile not in ("edge", "occupied"):
                        beyond[r["d"]["tile"]][tile] += 1
                        seen.add(dst)
    assert walk == b["K"]["walk"] and sorted(vocab) == b["K"]["materials"]
    assert dict(beyond) == b["K"]["beyond"]
    return [x["family"] + "/" + x["tile"] for x in b["S"]]


def inputs():
    for f in ["freeze.json", "development.json"]:
        assert all(digest(Path(k)) == v for k, v in load(ROOT / f)["files"].items())
    assert load(ROOT / "freeze.json")["calibration"] == digest(
        ROOT / "calibration.json"
    )
    for i, f in enumerate(load(ROOT / "donor-gate.json")["donors"]):
        assert digest(base("donor", i, "cold").with_suffix(".json")) == f


def compare_maps(current):
    prior = ROOT.parent / "mars-icml-v25-20261224"
    maps = set()
    for st in ("cal", "batch", "smoke"):
        for name in ["online"] if st == "cal" else ["online", "panels"]:
            maps.update(load(prior / st / (name + ".json"))["maps"])
    assert maps.isdisjoint(current)
    return len(maps)


def receipt():
    inputs()
    data = load(ROOT / "summary.json")
    seen = set(load(ROOT / "release.json")["maps"])
    counts = {}
    steps = {}
    for s in ("cal", "donor", "target", "craft", "panel", "cpanel"):
        files = [base(s, i, a) for i in range(STAGES[s]) for a in ARMS[s]]
        for suffix in (".gz", ".json", ".repeat"):
            actual = set((ROOT / s).glob("*-*" + suffix))
            expected = {p.with_suffix(suffix) for p in files}
            assert actual == expected | {
                p for p in actual if p.name.startswith(("audit-", "score-"))
            }
        for path in files:
            assert (
                digest(path.with_suffix(".json"))
                == load(path.with_suffix(".repeat"))["sha"]
            )
        counts[s] = len(files)
        steps[s] = len(files) * (80 if "panel" in s else 4200)
    for stage in ("target", "craft"):
        for i in range(STAGES[stage]):
            doc = load(ROOT / stage / f"score-{i}.json")
            assert len(doc["maps"]) == 80
            seen.update(doc["maps"])
        for a, m in data[stage]["means"].items():
            assert m["steps"] == 4200
            assert (
                abs(
                    m["auc"]
                    - sum(
                        m[k] * w
                        for k, w in zip(
                            ("initial", "early", "mid", "late", "end"), (1, 2, 2, 2, 1)
                        )
                    )
                    / 8
                )
                < 1e-12
            )
    assert len(seen) == data["maps"]
    old = compare_maps(seen)
    manifest = {
        str(f.relative_to(ROOT)): digest(f)
        for f in sorted(ROOT.rglob("*"))
        if f.is_file() and f.name not in ("inventory.json", "receipt.json")
    }
    publish(ROOT / "inventory.json", manifest)
    publish(
        ROOT / "receipt.json",
        dict(
            jobs=counts,
            steps=steps,
            include_repeats=2 * sum(steps.values()),
            maps=len(seen),
            v25_disjoint=old,
            inventory=digest(ROOT / "inventory.json"),
            files=len(manifest),
            verifier=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "donor":
        inputs()
        banks = [verify_donor(i) for i in range(STAGES["donor"])]
        print("verified", len(banks), Counter(x for bank in banks for x in bank))
        print("prior maps", compare_maps(set(load(ROOT / "donor-gate.json")["maps"])))
    elif sys.argv[1] == "receipt":
        receipt()
    elif sys.argv[1] == "check":
        assert load(ROOT / "receipt.json")["inventory"] == digest(
            ROOT / "inventory.json"
        )
        assert all(
            digest(ROOT / f) == v for f, v in load(ROOT / "inventory.json").items()
        )
        inputs()
        print("verified inventory and inputs")
    else:
        raise ValueError(sys.argv)
