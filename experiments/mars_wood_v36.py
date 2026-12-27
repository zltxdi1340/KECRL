"""A new seeded follow-up to the v35 gathering intervention."""

from pathlib import Path
from src.algorithms.mars_recheck_v29 import Recheck
import sys
from collections import Counter, defaultdict
from experiments import mars_access_v35 as x
from experiments import mars_access_panel_v35 as panel
from experiments.mars_access_v35 import old, v, check, bind, deepcopy, contrast

ID = "mars-wood-v36-20261226"
OUT = Path("results") / ID
STAGES = {"preflight": (2, 420, 420), "open": (32, 1260, 3360)}
ARMS = ("full", "wood", "other", "no_reuse", "memory")
WOOD = "acquire/wood"
SUMMARY = "3c2b7dd3a251215ee97b78c9c14a1d197e38171b760cc78263239e61354ff4f7"


def seeds(stage, i, j, *, post):
    assert 0 <= i < STAGES[stage][0] and 0 <= j < 5000
    b = 100000 * list(STAGES).index(stage) + 10000 * i
    life = b + 5000 * post + j
    return 2145000000 + life, 440000000 + b, 450000000 + life


def enabled(arm, key):
    if arm not in ARMS:
        raise ValueError(arm)
    return (
        arm == "full"
        or (arm == "wood" and key == WOOD)
        or (arm == "other" and key != WOOD)
    )


class MemoryRank(Recheck):
    """Set the memory score after ordinary probe scoring and before tie breaking."""

    def rank(self, hard, left):
        if self.arm == "memory":
            o = self._observation
            for option in hard:
                if (
                    option["kind"] == "probe"
                    and option["actions"] == ["do"]
                    and any(
                        o["inventory"][u] < 9
                        for u in self.yields.get(option["tile"], ())
                    )
                ):
                    option["score"] = 0.32
        return super().rank(hard, left)


class Fork(old.Fork, MemoryRank):
    def __init__(self, *args):
        super().__init__(*args)
        self.yields = defaultdict(set)

    def update(self, before, d, events):
        o = before
        for e in events:
            b = e["after"]
            if e["request"] == "do":
                for item in v.RESOURCES:
                    if check.achieved("acquire", item, o, b):
                        self.yields[o["near"][o["facing"]]].add(item)
            o = b
        return super().update(before, d, events)

    def rank(self, hard, left):
        if self.arm == "kecrl":
            return super().rank(hard, left)
        n = self.native
        orig = n.qualified
        try:
            n.qualified = {k: r for k, r in orig.items() if enabled(self.arm, k)}
            return super().rank(hard, left)
        finally:
            n.qualified = orig


def fork(parent, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    a = old.fork(parent, "full")
    a.arm = arm
    return a


def exclude(stage):
    known = x.exclude("open") | set(v.load(x.OUT / "open/gate.json")["maps"])
    for name in ["pilot", "labels"]:
        data = v.load(panel.OUT / (name + ".json"))
        for group in [data] if name == "pilot" else data:
            known.update(row["map_sha"] for row in group)
    if stage == "open":
        known.update(v.load(OUT / "preflight/gate.json")["maps"])
    return known


def design(stage):
    base = x.OUT / "open"
    cfg = x.design("open")
    assert cfg == v.load(base / "design.json")
    assert v.digest(base / "audit.json") == panel.AUDIT
    assert v.digest(base / "gate.json") == v.load(base / "audit.json")["gate"]
    assert v.digest(panel.OUT / "summary.json") == SUMMARY
    paths = [
        Path(__file__),
        Path("docs") / ID / "protocol.md",
        Path("scripts/mars_wood_v36.sh"),
        Path("tests/test_mars_wood_v36.py"),
        base / "audit.json",
        Path(panel.__file__),
        panel.OUT / "summary.json",
    ]
    for name in ("labels", "pilot"):
        path = panel.OUT / (name + ".json")
        assert v.digest(path) == v.load(panel.OUT / "summary.json")[name]
        paths.append(path)
    if stage == "open":
        paths.extend(
            OUT / "preflight" / (k + ".json") for k in ("design", "gate", "audit")
        )
    cfg["files"].update({str(p): v.digest(p) for p in paths})
    if stage == "open":
        assert (
            v.load(OUT / "preflight/design.json")["files"].items()
            <= cfg["files"].items()
        )
    n, w, b = STAGES[stage]
    cfg.update(
        n=n,
        prefix=w,
        continuation=b,
        arms=list(ARMS),
        workers=min(16, n),
        seeds=[list(seeds(stage, i, 0, post=False)) for i in range(n)],
    )
    return cfg


def differences(rows):
    def delta(row):
        a, w, o, b, m = [row["scores"][k]["metrics"]["new_minerals"] for k in ARMS]
        return dict(
            wood_given_others=a - o,
            wood_alone=w - b,
            full=a - b,
            others_alone=o - b,
            others_given_wood=a - w,
            interaction=a - w - o + b,
            full_memory=a - m,
            memory=m - b,
        )

    values = [delta(r) for r in rows]
    return {k: contrast([d[k] for d in values]) for k in values[0]}


here = sys.modules[__name__]
work = bind(
    old.work,
    STAGES=STAGES,
    ARMS=ARMS,
    Fork=Fork,
    seeds=seeds,
    fork=fork,
    simulate=bind(old.simulate, seeds=seeds),
    save=bind(old.save, OUT=OUT),
)
maps_for = bind(old.maps_for, STAGES=STAGES, ARMS=ARMS, exclude=exclude)
read = bind(check.read, f=here)
audit = bind(check.audit, f=here, read=read, replay=bind(check.replay, f=here))
audit_families = bind(
    x.verify,
    audit=audit,
    read=read,
    OUT=OUT,
    ARMS=ARMS,
    ALLOW={a: x.PREP + x.GATHER for a in ARMS},
)


def generate(arg):
    return work(arg)


def verify(arg):
    stage, group = arg
    result = audit_families(arg)
    for r in group[1:]:
        arm = r["arm"]
        calls = Counter(
            e["key"] for e in read(stage, r)["events"] if e["kind"] == "use"
        )
        assert all(enabled(arm, k) for k in calls)
        result["scores"][arm]["keys"] = dict(calls)
    return result


run = bind(
    x.run,
    design=design,
    OUT=OUT,
    generate=generate,
    maps_for=maps_for,
    ARMS=ARMS,
    verify=verify,
    differences=differences,
)

if __name__ == "__main__":
    run(*sys.argv[1:])
