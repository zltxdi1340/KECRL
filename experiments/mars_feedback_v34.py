"""Paired fork of the natural v32 stream. No intervention on player or world."""

import gzip, json, os, sys, tempfile, time, types, platform
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from functools import partial
from experiments import mars_cold_v32 as v
from experiments.audit_mars_priority_v32 import feasible
from experiments.icml_v30_dev import life_for, execute
from src.skills.mars_cold_v32 import TARGETS, Attempts
from src.knowledge.mars_tech_v31 import ConditionalEvidence

ID = "mars-feedback-v34-20261225"
OUT = Path("results") / ID
ARMS = ("full", "no_context", "reset", "no_reuse")
STAGES = {"preflight": (2, 420, 420), "open": (24, 1260, 3360)}


def seeds(stage, i, j, *, post):
    assert 0 <= i < STAGES[stage][0] and 0 <= j < 5000
    offset = 400000 * list(STAGES).index(stage) + 10000 * i
    life = offset + 5000 * post + j
    return 2142000000 + life, 400000000 + offset, 410000000 + life


class Fork(v.Learner):
    arm = "full"
    offset = 0

    def reset(self, j):
        super().reset(self.offset + j)

    def rank(self, hard, left):
        n = self.native
        old_n, old_q = n.history.n, n.qualified
        try:
            if self.arm == "no_context":
                n.history.n = n.tried.n
            if self.arm == "no_reuse":
                n.qualified = {}
            return super().rank(hard, left)
        finally:
            n.history.n, n.qualified = old_n, old_q


def fork(parent, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    a = deepcopy(parent)
    a.offset = a.j + 1
    a.arm = arm
    if arm == "reset":
        a.native.history = Attempts()
        a.native.responses = ConditionalEvidence()
        e = a.evidence
        e.snapshots.clear()
        e.active = None
        for c in (e.count, e.hits):
            for k in list(c):
                if k[0] == "do":
                    del c[k]
        e.seen = {k for k in e.seen if k[0] != "do"}
    return a


def simulate(stage, i, a, budget, post):
    observed = []
    start = a.steps
    idx = len(a.native.events)

    def make(*args):
        env = life_for(*args)
        act = env.act

        def measured(action):
            if action in TARGETS:
                k = TARGETS[action]
                prev = env.env._player.achievements[action]
                allowed = feasible(env.env._player, k)
            b = act(action)
            if action in TARGETS:
                assert env.env._player.achievements[action] - prev == int(allowed)
                observed.append([env.info["action"], allowed])
            return b

        env.act = measured
        return env

    runner = types.FunctionType(
        execute.__code__,
        dict(
            execute.__globals__,
            seeds=partial(seeds, post=post),
            life_for=make,
            aligned=lambda j, o, d: execute.__globals__["aligned"](a.offset + j, o, d),
        ),
        "execute",
        execute.__defaults__,
    )
    with tempfile.TemporaryDirectory(dir="tmp") as tmp:
        ds = list(runner(Path(tmp), stage, i, a, start + budget))
    assert a.steps == start + budget and sum(x["steps"] for x in ds) == budget
    assert all(
        not any(x["initial"]["inventory"][k] for k in (*v.RESOURCES, *v.TOOLS))
        for x in ds
    )
    assert [
        u["request"]
        for l in ds
        for r in l["records"]
        for u in r["events"]
        if u["request"] in TARGETS
    ] == [z[0] for z in observed]
    return dict(lives=ds, events=a.native.events[idx:], feasible=observed)


def save(stage, i, arm, data, write):
    p = OUT / stage / f"{i}-{arm}.gz"
    raw = v.encode(data)
    if write and not p.exists():
        with tempfile.NamedTemporaryFile(dir=p.parent) as fp:
            fp.write(gzip.compress(raw, mtime=0, compresslevel=2))
            fp.flush()
            os.link(fp.name, p)
    assert gzip.decompress(p.read_bytes()) == raw
    return dict(
        i=i, arm=arm, maps=[l["map_sha"] for l in data["lives"]], sha=v.digest(p)
    )


def work(task):
    stage, i, write = task
    _, warm, follow = STAGES[stage]
    start = time.monotonic()
    a = Fork(seeds(stage, i, 0, post=False)[1], "persistent")
    rows = [save(stage, i, "prefix", simulate(stage, i, a, warm, False), write)]
    for m in ARMS:
        b = fork(a, m)
        rows.append(save(stage, i, m, simulate(stage, i, b, follow, True), write))
        print(i, m, round(time.monotonic() - start, 2), flush=True)
    return rows


def exclude(stage):
    known = v.excluded()
    for d in ("pilot", "open"):
        known.update(v.load(v.OUT / d / "gate.json")["maps"])
    for name in ["audit", "qualified", "rollout"]:
        known.update(
            v.load(Path("results/mars-need-v33-20261225") / (name + ".json"))["maps"]
        )
    if stage == "open":
        known.update(v.load(OUT / "preflight" / "gate.json")["maps"])
    return known


def maps_for(stage, rows):
    maps = {}
    assert [(r["i"], r["arm"]) for r in rows] == [
        (i, k) for i in range(STAGES[stage][0]) for k in ("prefix", *ARMS)
    ]
    for r in rows:
        for j, h in enumerate(r["maps"]):
            assert maps.setdefault((r["i"], r["arm"] == "prefix", j), h) == h
    assert len(maps) == len(set(maps.values())) and exclude(stage).isdisjoint(
        maps.values()
    )
    return sorted(maps.values())


def design(stage):
    files = v.files()
    paths = [
        Path(__file__),
        Path("experiments/audit_mars_priority_v32.py"),
        Path("docs") / ID / "protocol.md",
        Path("src/environments/mars_transfer_v26.py"),
    ]
    if stage == "open":
        paths.extend(
            [
                OUT / "preflight" / "gate.json",
                OUT / "preflight" / "audit.json",
                Path("experiments/check_mars_feedback_v34.py"),
                Path("tests/test_mars_feedback_v34.py"),
            ]
        )
    files.update({str(p): v.digest(p) for p in paths})
    if stage == "open":
        assert v.load(OUT / "preflight" / "design.json")["files"].items() <= files.items()
    n, w, b = STAGES[stage]
    return dict(
        files=files,
        device="cpu",
        optimizer=None,
        n=n,
        prefix=w,
        continuation=b,
        arms=list(ARMS),
        workers=n,
        host=platform.node(),
        python=sys.version,
        executable=sys.executable,
    )


def run(stage, write):
    assert __debug__
    folder = OUT / stage
    cfg = design(stage)
    if write:
        folder.mkdir(parents=True, exist_ok=True)
        v.publish(folder / "design.json", cfg)
    assert v.load(folder / "design.json") == cfg
    with ProcessPoolExecutor(cfg["workers"]) as pool:
        rows = [
            r
            for group in pool.map(work, [(stage, i, write) for i in range(cfg["n"])])
            for r in group
        ]
    gate = dict(
        design=v.digest(folder / "design.json"), rows=rows, maps=maps_for(stage, rows)
    )
    assert design(stage) == cfg
    if write:
        v.publish(folder / "gate.json", gate)
    assert v.load(folder / "gate.json") == gate
    print("OK", stage, len(gate["maps"]))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run(sys.argv[1], sys.argv[2:] == ["publish"])
