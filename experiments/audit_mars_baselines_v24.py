"""Decision sensitivity on archived v24 development histories. No world or panel calls."""

import math
from collections import Counter
from functools import lru_cache
from pathlib import Path
import sys

from experiments.audit_mars_value_v24 import read
from experiments.mars_value_v24 import GROUPS, LIMIT, controller, publish, seeds
from src.algorithms.mars_ab_v23 import Evidence


def entropy(p):
    return -p * math.log(p) - (1 - p) * math.log1p(-p)


@lru_cache(maxsize=16384)
def predictive_mi(n, hits):
    """MI between two fresh Bernoulli labels sharing one Beta posterior."""
    if not 0 <= hits <= n:
        raise ValueError("invalid observations")
    p = (hits + 1) / (n + 2)
    return (
        entropy(p)
        - p * entropy((hits + 2) / (n + 3))
        - (1 - p) * entropy((hits + 1) / (n + 3))
    )


class Shadow(Evidence):
    def __init__(self, mode):
        super().__init__()
        if mode not in ("count", "predictive", "probe"):
            raise ValueError(mode)
        self.mode = mode

    def uncertainty(self, kind, tile):
        u, err, ig = super().uncertainty(kind, tile)
        if self.mode == "probe":
            # The information arm uses the third output only for direct probes.
            return u, err, u
        # For ValueOpen the second output enters development/use via residual().
        keys = [k for k in self.count if k[:2] == (kind, tile)]
        if not keys:
            return u, err, ig
        if self.mode == "count":
            vals = [9 / (self.count[k] + 3) ** 2 for k in keys]
        else:
            vals = [
                predictive_mi(self.count[k], self.hits[k]) / predictive_mi(0, 0)
                for k in keys
            ]
        return u, sum(vals) / len(vals), ig


def choice(d):
    return d["kind"], d.get("family"), d.get("direction"), tuple(d["actions"])


def audit(base, i, arm):
    assert base.name == "batch" and arm in ("joint", "information")
    modes = ("probe",) if arm == "information" else ("count", "predictive")
    agents = {k: controller(seeds("batch", i, 0)[1], arm) for k in ("actual", *modes)}
    counters = {k: Counter() for k in modes}
    for k in modes:
        agents[k].evidence = Shadow(k)
    budget = GROUPS["batch"][1]
    for j, life in enumerate(read(base, i, arm)):
        assert life["version"] == "v24" and life["j"] == j
        assert life["seeds"] == list(seeds("batch", i, j))
        for a in agents.values():
            assert a.steps == life["offset"]
            a.reset(j)
            a.rng.seed(life["seeds"][2])
        o = life["initial"]
        for r in life["records"]:
            actual = agents["actual"]
            left = min(LIMIT + life["offset"] - actual.steps, budget - actual.steps)
            state = actual.rng.getstate()
            d = actual.choose(o, left)
            assert d == {k: v for k, v in r["d"].items() if k != "aborted"}
            for k, c in counters.items():
                alt = agents[k]
                alt.rng.setstate(state)
                z = alt.choose(o, left)
                c["n"] += 1
                c["changed"] += int(choice(d) != choice(z))
                c["available"] += int(bool(d.get("values")))
                for kind in ("practice", "probe", "reuse"):
                    c[kind] += int(d["kind"] == kind)
                    c[kind + "_alt"] += int(z["kind"] == kind)
                    c[kind + "_flip"] += int((d["kind"] == kind) != (z["kind"] == kind))
            # Always condition the next decision on the recorded history.
            for a in agents.values():
                assert a.update(o, r["d"], r["events"]) == r["result"]
            o = r["events"][-1]["after"]
        for a in agents.values():
            assert a.evidence.history == life["evidence"]
            a.evidence.history = []
            assert a.steps == life["offset"] + life["steps"]
    assert all(a.steps == budget for a in agents.values())
    return {k: dict(v) for k, v in counters.items()}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    folder, out, i = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    publish(
        out / f"root-{i}.json",
        dict(root=i, **audit(folder, i, "joint"), **audit(folder, i, "information")),
    )
