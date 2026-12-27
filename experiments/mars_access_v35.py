"""Fresh matched histories for a factorial intervention on Mars technology reuse."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
from types import FunctionType

from experiments import mars_feedback_v34 as old
from experiments import check_mars_feedback_v34 as check
from experiments import trace_mars_feedback_v34 as raw
from experiments.stats_mars_icml_v25 import contrast
from src.skills.mars_cold_v32 import Attempts

v = old.v
ID = "mars-access-v35-20261226"
OUT = Path("results") / (ID + "-r2")
STAGES = {"preflight": (2, 420, 420), "open": (40, 1260, 3360)}
PREP = ("manufacture", "place")
GATHER = ("acquire",)
ALLOW = {
    "full": PREP + GATHER,
    "prep": PREP,
    "gather": GATHER,
    "no_reuse": (),
    "retry": (),
}
ARMS = tuple(ALLOW)
PRIOR = "712adae735536f109e10597ebabd4b4a43e30bef76e824cb852c5497a89e9fc7"


def seeds(stage, i, j, *, post):
    assert 0 <= i < STAGES[stage][0] and 0 <= j < 5000
    b = 100000 * list(STAGES).index(stage) + i * 10000
    life = b + post * 5000 + j
    return 2143000000 + life, 420000000 + b, 430000000 + life


class Retry(Attempts):
    def terms(self, state):
        n, a, h, s = super().terms(state)
        return n, a, h, 0.32 if h else s


class Fork(old.Fork):
    def rank(self, hard, left):
        if self.arm == "kecrl":  # Original, unrestricted common history.
            return super().rank(hard, left)
        n = self.native
        original = n.qualified
        try:
            n.qualified = {
                k: rule
                for k, rule in original.items()
                if k.split("/")[0] in ALLOW[self.arm]
            }
            return super().rank(hard, left)
        finally:
            n.qualified = original


def fork(parent, arm):
    if arm not in ALLOW:
        raise ValueError(arm)
    a = old.fork(parent, "full")
    a.arm = arm
    if arm == "retry":
        h = a.native.history
        r = Retry()
        r.n, r.actions, r.hits = h.n, h.actions, h.hits
        a.native.history = r
    return a


def bind(fn, **kwargs):
    """Reuse the archived loops with local bindings, leaving their modules untouched."""
    assert kwargs.keys() <= fn.__globals__.keys()
    return FunctionType(
        fn.__code__, {**fn.__globals__, **kwargs}, fn.__name__, fn.__defaults__
    )


def exclude(stage):
    known = old.exclude("open")
    known.update(v.load(old.OUT / "open/gate.json")["maps"])
    if stage == "open":
        known.update(v.load(OUT / "preflight/gate.json")["maps"])
    return known


simulate = bind(old.simulate, seeds=seeds)
save = bind(old.save, OUT=OUT)
work = bind(
    old.work,
    STAGES=STAGES,
    ARMS=ARMS,
    Fork=Fork,
    seeds=seeds,
    fork=fork,
    simulate=simulate,
    save=save,
)
maps_for = bind(old.maps_for, STAGES=STAGES, ARMS=ARMS, exclude=exclude)
# Bind to the importable module even when workers receive tasks via pickle.
here = sys.modules[__name__]
read = bind(check.read, f=here)
replay = bind(check.replay, f=here)
deepcopy = old.deepcopy
audit = bind(check.audit, f=here, read=read, replay=replay)


def design(stage):
    base = old.OUT / "open"
    assert v.digest(base / "audit.json") == PRIOR
    assert v.digest(base / "gate.json") == v.load(base / "audit.json")["gate"]
    assert v.digest(base / "design.json") == v.load(base / "gate.json")["design"]
    cfg = old.design("open")
    assert cfg == v.load(base / "design.json")
    paths = [
        Path(__file__),
        Path(raw.__file__),
        Path("docs") / ID / "protocol.md",
        Path("experiments/stats_mars_icml_v25.py"),
        Path("tests/test_mars_access_v35.py"),
        Path("scripts/mars_access_v35.sh"),
        base / "audit.json",
    ]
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
    n, warm, follow = STAGES[stage]
    cfg.update(
        n=n,
        prefix=warm,
        continuation=follow,
        arms=list(ARMS),
        workers=min(20, n),
        seeds=[list(seeds(stage, i, 0, post=False)) for i in range(n)],
    )
    return cfg


def differences(rows):
    def delta(row):
        a, p, g, b, r = [row["scores"][k]["metrics"]["new_minerals"] for k in ARMS]
        return dict(
            primary=a - b,
            prep_given_gather=a - g,
            gather_given_prep=a - p,
            prep_alone=p - b,
            gather_alone=g - b,
            interaction=a - p - g + b,
            retry=a - r,
        )

    values = [delta(row) for row in rows]
    return {k: contrast([x[k] for x in values]) for k in values[0]}


def generate(arg):
    return work(arg)


def verify(arg):
    stage, group = arg
    result = audit(arg)
    uses = {}
    for record in group[1:]:
        arm = record["arm"]
        families = [
            e["key"].split("/")[0]
            for e in read(stage, record)["events"]
            if e["kind"] == "use"
        ]
        assert set(families) <= set(ALLOW[arm])
        uses[arm] = {k: families.count(k) for k in PREP + GATHER}
        assert len(families) == result["scores"][arm]["metrics"].get("tech_use", 0)
    result["calls"] = uses
    if stage == "open":
        reader = bind(raw.read, ROOT=OUT / stage)
        trace = bind(raw.trace, read=reader, ARMS=ARMS)
        result["raw"] = trace((result, {r["arm"]: r["sha"] for r in group}))
        for branch in result["raw"].values():
            branch["second"] = {z: list(pair) for z, pair in branch["second"].items()}
    return result


def run(stage, mode):
    if not __debug__ or mode not in ("run", "check", "replay"):
        raise ValueError("requires assertions and run, check or replay")
    start = time.monotonic()
    folder = OUT / stage
    cfg = design(stage)

    def record(name, data):
        path = folder / (name + ".json")
        if mode == "run":
            v.publish(path, data)
        assert v.load(path) == data

    if mode == "run":
        folder.mkdir(parents=True, exist_ok=True)
    record("design", cfg)
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        if mode == "check":
            rows = v.load(folder / "gate.json")["rows"]
        else:
            args = [(stage, i, mode == "run") for i in range(cfg["n"])]
            rows = [r for group in pool.map(generate, args) for r in group]
        gate = dict(
            design=v.digest(folder / "design.json"),
            rows=rows,
            maps=maps_for(stage, rows),
        )
        record("gate", gate)
        print(
            "maps", len(gate["maps"]), "elapsed_s", time.monotonic() - start, flush=True
        )
        n = len(ARMS) + 1
        results = list(
            pool.map(verify, [(stage, rows[i : i + n]) for i in range(0, len(rows), n)])
        )
    assert design(stage) == cfg
    summary = dict(
        gate=v.digest(folder / "gate.json"), rows=results, effects=differences(results)
    )
    record("audit", summary)
    print(
        "OK",
        mode,
        stage,
        len(results),
        "elapsed_s",
        time.monotonic() - start,
        "audit",
        v.digest(folder / "audit.json"),
        summary["effects"],
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
