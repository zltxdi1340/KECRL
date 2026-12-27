"""Paired, task-free diagnostic in the four native Mars rule sets used in v1."""

from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

from experiments import mars_wood_v36 as w
from experiments import mars_preflight_v1
from experiments.mars_wood_v36 import (
    v,
    x,
    panel,
    old,
    check,
    bind,
    deepcopy,
    fork,
    contrast,
)
from src.environments import mars_worlds_v37 as native
from src.skills import mars_tech_v31 as tech
from src.skills.mars_open_v17 import Skills

ID = "mars-worlds-v37-20261226"
OUT = Path("results") / ID
WORLDS = native.WORLDS
ARMS = w.ARMS
STAGES = {"preflight": (4, 420, 420), "open": (48, 1260, 3360)}
PRIOR = "e4497b149d1119cc61916e9ce83656fe775e3b09fec997247f6bada6450fe5ca"
assert WORLDS == mars_preflight_v1.WORLDS


def world_for(i):
    return WORLDS[i % len(WORLDS)]


def seeds(stage, i, j, *, post):
    assert 0 <= i < STAGES[stage][0] and 0 <= j < 5000
    b = list(STAGES).index(stage) * 100000 + i * 10000
    offset = b + 5000 * post + j
    return 2146000000 + offset, 460000000 + b, 470000000 + offset


class Fork(w.Fork):
    def __init__(self, seed, mode):
        super().__init__(seed, mode)
        self.skills = Skills(seed, False)
        self.skills.scope["name"] = tech.SCOPE["name"]
        self.native.templates.movement = self.skills
        assert set(self.native.templates.libraries) == {
            "acquire",
            "manufacture",
            "place",
            "contact",
        }


def scope(i):
    # Only the opaque implementation contract changes. No rule data enter ranking.
    return patch.object(
        tech, "SCOPE", dict(tech.SCOPE, name="native37-" + world_for(i))
    )


def make_life(world, craft, folder, ws, limit, fast=True):
    assert not craft and fast
    return native.NativeLife(world, folder, ws, limit)


def generate(arg):
    i = arg[1]
    simulate = bind(
        old.simulate, seeds=seeds, life_for=partial(make_life, world_for(i))
    )
    with scope(i):
        return bind(
            w.work,
            STAGES=STAGES,
            Fork=Fork,
            seeds=seeds,
            simulate=simulate,
            save=bind(old.save, OUT=OUT),
        )(arg)


def exclude(stage):
    known = w.exclude("open") | set(v.load(w.OUT / "open/gate.json")["maps"])
    if stage == "open":
        known.update(v.load(OUT / "preflight/gate.json")["maps"])
    return known


maps_for = bind(old.maps_for, STAGES=STAGES, ARMS=ARMS, exclude=exclude)
here = sys.modules[__name__]
read = bind(check.read, f=here)
audit = bind(check.audit, f=here, read=read, replay=bind(check.replay, f=here))
families = bind(w.audit_families, audit=audit, read=read, OUT=OUT)
audit_calls = bind(w.verify, audit_families=families, read=read)


def cells(counts):
    return [[counts[z, t, 0], counts[z, t, 1]] for z, t in panel.CELLS]


def verify(arg):
    stage, group = arg
    i = group[0]["i"]
    assert all(r["i"] == i for r in group)
    with scope(i):
        result = audit_calls(arg)
    result["world"] = world_for(i)
    prefix = panel.observations(read(stage, group[0]))
    result["prefix_cells"] = cells(prefix)
    for r in group[1:]:
        data = read(stage, r)
        assert all(
            not e["request"].startswith("paddle")
            for life in data["lives"]
            for rec in life["records"]
            for e in rec["events"]
        )
        score = result["scores"][r["arm"]]
        score["cells"] = cells(prefix + panel.observations(data))
        score["covered"] = sum(bool(a + b) for a, b in score["cells"])
        score["wood_calls"] = score["keys"].get(w.WOOD, 0)
        score["new"] = sorted(score["new"])
    return result


def differences(rows):
    out = {}
    for world in WORLDS:
        subset = [r for r in rows if world == r["world"]]
        assert len(subset) * len(WORLDS) == len(rows)
        out[world] = dict(
            counts={
                a: {
                    k: sum(r["scores"][a][k] for r in subset)
                    for k in ("covered", "wood_calls")
                }
                for a in ARMS
            },
            contrasts=w.differences(subset),
        )
    return out


def design(stage):
    base = w.OUT / "open"
    assert v.digest(base / "audit.json") == PRIOR
    assert v.digest(base / "gate.json") == v.load(base / "audit.json")["gate"]
    assert v.digest(base / "design.json") == v.load(base / "gate.json")["design"]
    cfg = w.design("open")
    assert cfg == v.load(base / "design.json")
    paths = [
        Path(__file__),
        Path(native.__file__),
        Path(mars_preflight_v1.__file__),
        Path("docs") / ID / "protocol.md",
        Path("tests/test_mars_worlds_v37.py"),
        Path("experiments/mars_worlds_panel_v37.py"),
        Path("scripts/mars_worlds_v37.sh"),
        base / "audit.json",
        base / "gate.json",
        base / "design.json",
        *(native.config(z) for z in WORLDS),
        *sorted(Path(native.mars.__file__).parent.glob("*.py")),
        *sorted(Path("src/environments").glob("mars_*.py")),
        *sorted(Path("src/algorithms").glob("mars_*.py")),
        *sorted(Path("src/skills").glob("mars_*.py")),
        *sorted(Path("src/knowledge").glob("mars_*.py")),
    ]
    if stage == "open":
        paths.extend(
            OUT / "preflight" / (k + ".json")
            for k in ("design", "gate", "audit", "panel")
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
        workers=min(n, 16),
        worlds=[world_for(i) for i in range(n)],
        strokes=False,
        seeds=[list(seeds(stage, i, 0, post=False)) for i in range(n)],
    )
    return cfg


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
