"""Same native action intervention with the earlier Crafter adapter."""

from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
import sys
from unittest.mock import patch

import crafter
from experiments import mars_worlds_v37 as m, audit_mars_worlds_v37 as fix
from experiments.mars_worlds_v37 import (
    check,
    bind,
    v,
    w,
    old,
    panel,
    ARMS,
    fork,
    deepcopy,
)
from experiments import mars_worlds_panel_v37 as p
from src.environments import crafter_native_v38 as native

ID = "crafter-native-v38-20261226"
OUT = Path("results") / ID
WORLDS = ("crafter",)
STAGES = {"preflight": (1, 420, 420), "open": (12, 1260, 3360)}
Fork = m.Fork
here = sys.modules[__name__]
PRIOR = "c0a1e8c86fb61433d4a988cd3633110730535fa7acce94c7a3de22e0f43a099b"


def world_for(i):
    return "crafter"


def scope(i):
    return patch.object(m.tech, "SCOPE", dict(m.tech.SCOPE, name="native38-crafter"))


def seeds(stage, i, j, *, post):
    assert 0 <= i < STAGES[stage][0] and 0 <= j < 5000
    b = list(STAGES).index(stage) * 100000 + i * 10000
    d = b + 5000 * post + j
    return 2145530000 + d, 480000000 + b, 490000000 + d


def index(stage, i):
    assert 0 <= i < STAGES[stage][0]
    return (329 if stage == "open" else 328) + i


def cases(arg):
    return bind(panel.cases, life_for=native.native_life)(index(*arg))


def generate(arg):
    simulate = bind(
        old.simulate,
        seeds=seeds,
        life_for=native.native_life,
        feasible=bind(old.feasible, constants=crafter.constants),
    )
    with scope(arg[1]):
        return bind(
            w.work,
            STAGES=STAGES,
            Fork=Fork,
            seeds=seeds,
            simulate=simulate,
            save=bind(old.save, OUT=OUT),
        )(arg)


def exclude(stage):
    seen = m.exclude("open") | set(v.load(fix.ROOT / "gate.json")["maps"])
    seen.update(
        u["map_sha"]
        for g in v.load(m.OUT / "preflight/panel.json")["labels"]
        for u in g
    )
    if stage == "open":
        seen.update(v.load(OUT / "preflight/gate.json")["maps"])
    return seen


maps_for = bind(m.maps_for, STAGES=STAGES, exclude=exclude)
read = bind(check.read, f=here)
core_audit = bind(check.audit, f=here, read=read, replay=bind(check.replay, f=here))
audit = bind(fix.audit, m=SimpleNamespace(audit=core_audit, read=read, STAGES=STAGES))
families = bind(m.families, audit=audit, read=read, OUT=OUT)
calls = bind(m.audit_calls, audit_families=families, read=read)
verify_row = bind(
    m.verify, audit_calls=calls, read=read, scope=scope, world_for=world_for
)


def verify(arg):
    return verify_row(arg)


def design(stage):
    cfg = m.design("open")
    assert cfg == v.load(fix.ROOT / "design.json")
    assert (
        v.digest(fix.ROOT / "gate.json") == fix.GATE
        and v.digest(fix.ROOT / "audit.json") == PRIOR
    )
    assert v.load(fix.ROOT / "audit.json")["gate"] == fix.GATE
    assert v.load(fix.ROOT / "gate.json")["design"] == v.digest(
        fix.ROOT / "design.json"
    )
    assert metadata.version("crafter") == "1.8.3"
    root = Path(crafter.__file__).parent
    files = [
        Path(__file__),
        Path(native.__file__),
        Path(fix.__file__),
        Path("scripts/crafter_native_v38.sh"),
        Path("tests/test_crafter_native_v38.py"),
        Path("docs") / ID / "protocol.md",
        fix.ROOT / "audit.json",
        fix.ROOT / "gate.json",
        fix.ROOT / "audit-design-v2.json",
        *sorted(root.glob("*.py")),
        root / "data.yaml",
    ]
    if stage == "open":
        files.extend(
            OUT / "preflight" / (k + ".json")
            for k in ("design", "gate", "audit", "panel")
        )
    cfg["files"].update({str(q): v.digest(q) for q in files})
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
        worlds=["crafter"] * n,
        workers=n,
        seeds=[list(seeds(stage, i, 0, post=False)) for i in range(n)],
        crafter=metadata.version("crafter"),
    )
    return cfg


run = bind(
    m.run,
    design=design,
    OUT=OUT,
    generate=generate,
    maps_for=maps_for,
    verify=verify,
    differences=bind(m.differences, WORLDS=WORLDS),
)
score = bind(p.score, m=here, index=index)
evaluate = bind(p.run, m=here, cases=cases, score=score)

if __name__ == "__main__":
    stage, mode = sys.argv[1:]
    run(stage, mode)
    evaluate(stage, mode)
