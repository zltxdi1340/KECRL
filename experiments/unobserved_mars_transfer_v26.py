"""Secondary, post-protocol descriptive analysis of unanswered donor items."""

from collections import Counter, defaultdict
from statistics import mean
from pathlib import Path
import sys
from experiments.mars_transfer_v26 import (
    ROOT,
    STAGES,
    load,
    base,
    publish,
    digest,
    artifacts,
)
from experiments.stats_mars_icml_v25 import contrast
from experiments.audit_mars_ab_v23 import b_score

ARMS = ("cold", "K", "S", "KS", "P", "KP")
DOC = Path("docs") / ROOT.name / "unobserved.md"


def lock():
    assert not any(
        (ROOT / f).exists() for f in ("release.json", "panel", "cpanel", "summary.json")
    )
    publish(
        ROOT / "unobserved-lock.json",
        dict(
            files={
                str(f): digest(f) for f in [DOC, Path(__file__), ROOT / "freeze.json"]
            },
            donors=digest(ROOT / "donor-gate.json"),
        ),
    )


def group(i):
    b = load(base("donor", i, "cold").with_suffix(".json"))["bank"]
    seen = {(a, z, f) for a, z, f, n, h in b["K"]["rows"] if n}
    panel = artifacts("panel", i, "panel")
    keys = {(p["kind"], p["tile"], p["field"]) for p in panel}
    assert len(keys) == 20
    missing = keys - seen
    if not missing:
        return None
    subset = [p for p in panel if (p["kind"], p["tile"], p["field"]) in missing]
    out = {}
    for a in ARMS:
        ds = artifacts("target", i, a)
        history = [e for d in ds for e in d["evidence"]]
        counts = Counter(tuple(e[1:4]) for e in history)
        score = b_score(history, subset, 4200)
        covered = sorted("/".join(k) for k in missing if counts[k])
        assert score["covered"] == len(covered)
        out[a] = dict(
            covered=len(covered),
            left=len(missing) - len(covered),
            auc=score["auc"],
            end=score["curve"][-1],
            new=sum(counts[k] for k in missing),
            old=sum(counts[k] for k in keys - missing),
            items=covered,
        )
    return dict(missing=sorted("/".join(k) for k in missing), arms=out)


def main():
    assert load(ROOT / "receipt.json")["inventory"] == digest(ROOT / "inventory.json")
    assert all(
        digest(Path(f)) == h
        for f, h in load(ROOT / "unobserved-lock.json")["files"].items()
    )
    rows = [group(i) for i in range(STAGES["target"])]
    valid = [d for d in rows if d]
    if not valid:
        publish(ROOT / "unobserved.json", dict(roots=0))
        return
    means = {
        a: {
            k: mean(d["arms"][a][k] for d in valid)
            for k in ("covered", "left", "auc", "end", "new", "old")
        }
        for a in ARMS
    }
    by_item = defaultdict(Counter)
    for d in valid:
        for k in d["missing"]:
            by_item[k]["roots"] += 1
            for a in ARMS:
                by_item[k][a] += int(k in d["arms"][a]["items"])
    diff = {
        a
        + "-"
        + b: {
            k: contrast([sign * (d["arms"][a][k] - d["arms"][b][k]) for d in valid])
            for k, sign in [("covered", 1), ("auc", -1)]
        }
        for a, b in [("K", "cold"), ("S", "cold"), ("KS", "K"), ("KS", "S")]
    }
    publish(
        ROOT / "unobserved.json",
        dict(
            roots=len(valid),
            missing=mean(len(d["missing"]) for d in valid),
            means=means,
            items=dict(by_item),
            differences=diff,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1] == "lock":
        lock()
    elif sys.argv[1] == "report":
        main()
    else:
        raise ValueError(sys.argv)
