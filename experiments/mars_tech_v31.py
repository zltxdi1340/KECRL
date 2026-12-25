"""Independent native affordance discovery, qualification, transfer and controls."""

from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import tempfile, sys, time, platform
from itertools import chain
from experiments import icml_v30 as v
from experiments.icml_v30 import publish, digest, load
from experiments.check_icml_v30 import LOCK
from experiments.mars_v30_causal import OUT as PREVIOUS
from src.environments.mars_open_v17 import SOURCE
from src.environments.mars_tech_v31 import bench
from src.skills.mars_tech_v31 import (
    TechSkills,
    BINDINGS,
    STRUCTURES,
    TOOLS,
    RESOURCES,
    STATIONS,
    achieved,
)
from src.knowledge.mars_tech_v31 import ConditionalEvidence

ID = "mars-tech-v31-20261225"
OUT = Path("results") / ID
FACES = (
    "grass",
    "tree",
    "path",
    "water",
    "stone",
    "coal",
    "sand",
    "iron",
    "diamond",
    "lava",
)
WORKERS = 16


def control():
    assert __debug__ and v.confirm() == LOCK
    assert (
        digest(PREVIOUS / "receipt.json")
        == "94e5ea3cd36d7d168f3188e41b6d344dfa15fc04362e70cbe40418d42bce6cc2"
    )
    paths = [
        Path(__file__),
        Path("docs") / ID / "protocol.md",
        SOURCE,
        *[
            Path("src") / p / "mars_tech_v31.py"
            for p in ("knowledge", "skills", "environments")
        ],
        Path("src/capabilities.py"),
        Path("src/skills/models.py"),
        Path("src/skills/contracts.py"),
        Path("src/knowledge/contracts.py"),
    ]
    return {str(p): digest(p) for p in paths}


def excluded():
    prev = v.exclusions()
    for stage in ("online", "panel"):
        for root in (PREVIOUS, v.OUT):
            prev.update(load(root / (stage + ".json"))["maps"])
    for r in load(v.OUT / "pilot.json")["rows"]:
        prev.update(r["maps"])
    return prev


def discovery():
    rich = dict.fromkeys(RESOURCES, 5)
    for j, z in enumerate(FACES):
        for tool in (None, *TOOLS):
            yield dict(
                action="do",
                stock={tool: 1} if tool else {},
                stations=[],
                face=z,
                group=j,
            )
        for b in STRUCTURES:
            yield dict(action="place_" + b, stock=rich, stations=[], face=z, group=j)
    for j, tool in enumerate(TOOLS):
        for mask in range(4):
            yield dict(
                action="make_" + tool,
                stock=rich,
                stations=[s for k, s in enumerate(STATIONS) if mask >> k & 1],
                face="grass",
                group=10 + j,
            )


def cases(skills, stage):
    for j, (key, r) in enumerate(sorted(skills.rules.items())):
        for rep in range(2):
            face = (
                r.faces[(rep + 2 * (stage == "transfer")) % len(r.faces)]
                if r.faces
                else "grass"
            )
            base = dict(
                group=2 * j + rep,
                key=key,
                ref=r.ref,
                stock=dict(r.requires),
                stations=list(r.stations),
                face=face,
                action=r.action,
                drop=None,
            )
            yield base
            if stage != "transfer":
                continue
            for k, n in r.requires:
                yield dict(base, stock={**base["stock"], k: n - 1}, drop=k)
            for s in r.stations:
                yield dict(base, stations=[x for x in r.stations if x != s], drop=s)


def identify(stage, idx, spec):
    role = ("discover", "qualify", "transfer").index(stage)
    return dict(
        **spec,
        role=stage,
        id=f"{stage}/{idx}",
        seed=2136100000 + role * 100000 + spec["group"],
        rotation=(spec["group"] + role) % 4,
    )


def trial(task):
    case, skills = task
    ws = case["seed"]
    v.original.seed_world(ws)
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        l = bench(
            Path(tmp) / "world",
            ws,
            case["face"],
            case["stock"],
            case["stations"],
            case["rotation"],
        )
        a = l.observation()
        action = case["action"]
        module = None
        if skills is not None:
            key = case["key"]
            r = skills.rules[key]
            assert r.ref == case["ref"] and action == r.action
            if case["role"] == "qualify":
                assert not skills.resolve(key, a)
                if not r.applicable(a):
                    raise ValueError("malformed qualification state")
            else:
                m = skills.resolve(key, a)
                if case["drop"] is None:
                    if m is None:
                        return dict(
                            **case,
                            before=a,
                            after=a,
                            steps=0,
                            map_sha=l.initial,
                            module=None,
                        )
                    action = skills.offers(a)[key]
                    module = m.module_id
                else:
                    assert m is None
        b = l.act(action)
        assert l.steps == 1
        return dict(
            **case, before=a, after=b, steps=1, map_sha=l.initial, module=module
        )


def audit_maps(rows, prev):
    maps = {}
    for r in rows:
        assert maps.setdefault(r["seed"], r["map_sha"]) == r["map_sha"]
    assert len(set(maps.values())) == len(maps) and prev.isdisjoint(maps.values())
    prev.update(maps.values())


def fit(rows):
    assert len(rows) == 124
    bank = ConditionalEvidence()
    for idx, r in enumerate(rows):
        assert (
            r["id"] == f"discover/{idx}" and r["role"] == "discover" and r["steps"] == 1
        )
        bank.add(r["id"], r["before"], r["action"], r["after"])
    s = TechSkills(31)
    s.freeze(
        [
            (x["before"], x["action"], x["after"])
            for x, e in zip(rows, bank.rows)
            if e.evidence_validity == "valid"
        ],
        {x["map_sha"] for x in rows},
    )
    return s, bank


def register(s, rows):
    assert len(rows) == 2 * len(s.rules)
    for r in rows:
        assert r["role"] == "qualify" and r["steps"] == 1
        s.check(r["key"], r["map_sha"], r["before"], r["action"], r["after"], r["ref"])
    return {
        m.spi_id: asdict(m) for lib in s.native.values() for m in lib.modules.values()
    }


def stats(s, rows):
    stat = {}
    for k, r in s.rules.items():
        checks = s.checks[k]
        items = [x for x in rows if x["key"] == k]
        positive = [x for x in items if x["drop"] is None]
        drops = [x for x in items if x["drop"] is not None]
        assert len(positive) == 2 and len(drops) == 2 * (
            len(r.requires) + len(r.stations)
        )
        outcomes = []
        for x in items:
            a = x["before"]
            m = s.resolve(k, a)
            assert (m.module_id if m else None) == x["module"] and r.ref == x["ref"]
            if x["drop"] is not None:
                assert x["steps"] == 1 and m is None
                outcomes.append(achieved(r.family, r.item, a, x["after"]))
        stat[k] = dict(
            checks=sum(ok for _, ok in checks),
            registered="mars31/" + k in s.native[r.family].spis
            and any(
                m.spi_id == "mars31/" + k for m in s.native[r.family].modules.values()
            ),
            uses=sum(x["steps"] for x in positive),
            passed=sum(
                bool(x["module"]) and r.passes(x["before"], x["after"])
                for x in positive
            ),
            removed=len(drops),
            still_succeeded=sum(outcomes),
        )
    return stat


def inventory(s):
    return {k: asdict(r) for k, r in s.rules.items()}


def run():
    files = control()
    OUT.mkdir(exist_ok=True, parents=True)
    publish(
        OUT / "design.json",
        dict(
            files=files,
            exe=sys.executable,
            version=sys.version,
            device="cpu",
            optimizer=None,
            workers=WORKERS,
            platform=platform.platform(),
            lock=LOCK,
        ),
    )
    previous = excluded()
    s = None
    clock = time.monotonic()
    steps = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for role in ("discover", "qualify", "transfer"):
            specs = discovery() if s is None else cases(s, role)
            tasks = [(identify(role, j, b), s) for j, b in enumerate(specs)]
            rows = list(pool.map(trial, tasks))
            audit_maps(rows, previous)
            assert control() == files
            publish(OUT / (role + ".json"), dict(rows=rows))
            steps[role] = sum(r["steps"] for r in rows)
            if role == "discover":
                s, bank = fit(rows)
                publish(
                    OUT / "frozen.json",
                    dict(
                        rules=inventory(s),
                        discovery=digest(OUT / "discover.json"),
                        evidence=[asdict(x) for x in bank.rows],
                    ),
                )
            elif role == "qualify":
                modules = register(s, rows)
                publish(
                    OUT / "modules.json",
                    dict(
                        modules=modules,
                        frozen=digest(OUT / "frozen.json"),
                        qualification=digest(OUT / "qualify.json"),
                    ),
                )
            print(
                role,
                steps[role],
                len(s.rules),
                round(time.monotonic() - clock, 2),
                flush=True,
            )
    publish(
        OUT / "lab.json",
        dict(
            steps=steps,
            bindings=sum(map(len, BINDINGS.values())),
            stats=stats(s, rows),
            files={
                f: digest(OUT / f)
                for f in (
                    "design.json",
                    "discover.json",
                    "frozen.json",
                    "qualify.json",
                    "modules.json",
                    "transfer.json",
                )
            },
        ),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
