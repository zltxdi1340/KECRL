"""Readout of v32 priorities after real, paired tool-use evidence. No policy edits."""

import gzip, json, sys, tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from experiments import mars_cold_v32 as base
from experiments.icml_v30_dev import seed_world
from src.environments.mars_tech_v31 import bench
from src.skills.mars_cold_v32 import achieved

ID = "mars-need-v33-20261225"
OUT = Path("results") / ID
OPEN = base.OUT / "open"
PRE = base.OUT / "priority" / "audit.json"
PICK, SWORD = "manufacture/stone_pickaxe", "manufacture/stone_sword"
WOOD = "wood_pickaxe"
ORE = "acquire/iron"
PAIR = (PICK, SWORD)
MATERIALS = ("stone", "iron")
WORKERS = 12


def prior_files():
    assert (
        __debug__
        and base.digest(PRE)
        == "1940b1848dd493bffc1b43124fb89340c3961536a8dc987d8c2ebb0641ab588c"
    )
    assert (
        base.digest(OPEN / "audit.json")
        == "b516e74c52e0eb202b03caa7a79a291b57772362d6db0b7a6e99cab3b58e0351"
    )
    gate = base.load(OPEN / "gate.json")
    assert base.digest(OPEN / "gate.json") == base.load(OPEN / "audit.json")["gate"]
    assert base.digest(OPEN / "design.json") == gate["design"]
    files = base.load(OPEN / "design.json")["files"]
    assert base.files().items() <= files.items() and all(
        base.digest(Path(k)) == v for k, v in files.items()
    )
    return gate


class Support:
    def __init__(self):
        self.bare = None
        self.wood = {}
        self.fail_iron = None
        self.hit_iron = None

    def add(self, j, t, a, act, b, placed):
        z = a["near"][a["facing"]]
        dst = tuple(base.shift(tuple(a["pos"]), a["facing"]))
        if act == "place_stone" and z != "stone" and b["near"][a["facing"]] == "stone":
            placed.add(dst)
        if act != "do" or z not in MATERIALS or dst in placed or a["inventory"][z] >= 9:
            return
        if (
            a["dead"]
            or a["sleeping"]
            or b["dead"]
            or a["pos"] != b["pos"]
            or a["facing"] != b["facing"]
        ):
            return
        picks = {k for k in base.TOOLS if k.endswith("_pickaxe") and a["inventory"][k]}
        hit = achieved("acquire", z, a, b)
        if z == "stone":
            if not picks and not hit and self.bare is None:
                self.bare = t
            if self.bare and hit and picks == {WOOD}:
                self.wood.setdefault(j, t)
        elif not hit and picks == {WOOD} and self.fail_iron is None:
            self.fail_iron = t
        elif hit and "stone_pickaxe" in picks and self.hit_iron is None:
            self.hit_iron = t


def prefix(row, choices):
    i = row["i"]
    f = OPEN / f"{i}-persistent.gz"
    assert base.digest(f) == row["sha"]
    data = json.loads(gzip.decompress(f.read_bytes()))
    actor = base.Learner(base.seeds("open", i, 0)[1], "persistent")
    state = Support()
    chosen = None
    info = dict(i=i, snapshot=None, opportunities=[])
    for j, l in enumerate(data["lives"]):
        assert l["map_sha"] == row["maps"][j] and l["seeds"] == list(
            base.seeds("open", i, j)
        )
        actor.reset(j)
        actor.rng.seed(l["seeds"][2])
        o = l["initial"]
        placed = set()
        for rec in l["records"]:
            left = min(420 - actor.steps + l["offset"], base.BUDGET - actor.steps)
            d = actor.choose(o, left)
            if rec["d"].get("aborted"):
                assert d["kind"] == "probe"
                d["aborted"] = True
            assert d == rec["d"] and actor.menu == rec["menu"]
            if chosen is not None and d["kind"] == "tech_try":
                r = choices[actor.steps + 1]
                assert r["chosen"] == d["tech"]
                if set(PAIR) <= set(r["eligible"]):
                    info["opportunities"].append(
                        dict(
                            t=r["t"],
                            j=j,
                            choice=d["tech"],
                            fail=state.fail_iron,
                            hit=state.hit_iron,
                        )
                    )
            a = o
            for dt, e in enumerate(rec["events"], 1):
                state.add(j, actor.steps + dt, o, e["request"], e["after"], placed)
                o = e["after"]
            assert actor.update(a, d, rec["events"]) == rec["result"]
        assert actor.evidence.history == l["evidence"]
        actor.evidence.history = []
        if (
            chosen is None
            and len(state.wood) >= 2
            and all(actor.native.versions[k] == 0 for k in PAIR)
        ):
            chosen = deepcopy(actor)
            n = chosen.native
            guard = n.qualified.get("acquire/stone")
            required = (
                guard is not None and (WOOD, 1) in guard.rules["acquire/stone"].requires
            )
            used = any(
                e["key"] == "acquire/stone" and e["kind"] == "use" and e["ok"]
                for e in n.events
            )
            info["snapshot"] = dict(
                j=j,
                steps=actor.steps,
                bare=state.bare,
                wood=sorted(state.wood.items()),
                guard=required,
                used=required and used,
                qualified=sorted(n.qualified),
                pending=sorted(n.pending),
            )
    assert actor.steps == base.BUDGET and base.encode(
        actor.native.events
    ) == base.encode(data["skills"])
    info.update(repeated=len(state.wood) >= 2, iron_success=state.hit_iron)
    return chosen, info


def trial(i, slot, face, stock, act, table=False):
    seed = 2141000000 + 100 * i + slot
    seed_world(seed)
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        env = bench(
            Path(folder) / "scene", seed, face, stock, ["table"] if table else [], i % 4
        )
        a = env.observation()
        b = env.act(act)
        assert (
            env.steps == 1
            and not b["dead"]
            and a["pos"] == b["pos"]
            and a["facing"] == b["facing"]
        )
        return dict(slot=slot, seed=seed, map_sha=env.initial, a=a, action=act, b=b)


def inject(agent, x):
    a, act, b = x["a"], x["action"], x["b"]
    agent.reset(agent.j + 1)
    agent.evidence.select(a)
    before = agent.steps
    agent.update(
        a,
        dict(kind="diagnostic", actions=[act]),
        [dict(request=act, action=act, after=b)],
    )
    assert (
        agent.steps == before + 1
        and agent.native.responses.rows[-1].evidence_validity == "valid"
    )


def readout(actor, o, i):
    a = deepcopy(actor)
    a.reset(a.j + 1)
    a.rng.seed(390000000 + i)
    d = a.choose(o, 420)
    menu = {r[0]: r[1:5] for r in a.menu["technology"]}
    assert set(PAIR) <= menu.keys()
    return dict(menu=menu, gap=menu[PICK][-1] - menu[SWORD][-1], choice=d)


def offered(actor, obs):
    return any(
        k == ORE and kind == "tech_check" for kind, k, _ in actor.native.executable(obs)
    )


def challenge(actor, i):
    trials = []

    def step(*args):
        x = trial(i, *args)
        trials.append(x)
        return x

    current = {}
    for face in MATERIALS:
        tests = [
            step(3, face, dict(wood=1, stone=1, wood_pickaxe=1), action, True)
            for action in ("make_stone_pickaxe", "make_stone_sword", "do")
        ]
        current[face] = tests[0]["a"]
        assert all(x["a"] == current[face] for x in tests)
        for x, k in zip(tests, PAIR):
            assert achieved(*k.split("/"), x["a"], x["b"])
        assert achieved("acquire", face, tests[-1]["a"], tests[-1]["b"]) == (
            face == "stone"
        )
    tools = [WOOD, "stone_pickaxe", "stone_sword"]
    if i % 2:
        tools[1:] = tools[1:][::-1]
    agents = {}
    scores = {}
    conditions = {}
    for face in MATERIALS:
        a = deepcopy(actor)
        for slot, tool in enumerate(tools):
            x = step(slot, face, {tool: 1}, "do")
            if face == "iron":
                conditions[tool] = x["a"]
            hit = achieved("acquire", face, x["a"], x["b"])
            assert hit == (tool == ("stone_pickaxe" if face == "iron" else WOOD))
            inject(a, x)
        assert a.native.history.actions == actor.native.history.actions
        assert set(a.native.qualified) == set(actor.native.qualified)
        agents[face] = a
        scores[face] = {z: readout(a, o, i) for z, o in current.items()}
    new = agents["iron"]
    guard = new.native.pending[ORE].rules[ORE]
    assert (
        guard.requires == (("stone_pickaxe", 1),)
        and ORE not in agents["stone"].native.pending
    )
    verify = deepcopy(new)
    verify.reset(verify.j + 1)
    checks = {k: offered(verify, o) for k, o in conditions.items()}
    assert checks == {k: k == "stone_pickaxe" for k in tools}
    control = {}
    for k in PAIR:
        a = deepcopy(new)
        x = step(4, "grass", {}, "make_" + k.split("/")[1])
        assert not achieved(*k.split("/"), x["a"], x["b"])
        inject(a, x)
        control[k] = readout(a, current["iron"], i)
    assert len(trials) == 14
    return dict(trials=trials, scores=scores, checks=checks, control=control)


def work(task):
    row, choices = task
    actor, info = prefix(row, choices)
    if actor is not None:
        info["experiment"] = challenge(actor, row["i"])
    return info


def summarize(rows):
    counts = Counter()
    for row in rows:
        counts["repeated"] += int(row["repeated"])
        if not row["snapshot"]:
            continue
        counts["roots"] += 1
        for k in ("guard", "used"):
            counts[k] += int(row["snapshot"][k])
        counts["natural_roots"] += int(bool(row["opportunities"]))
        for x in row["opportunities"]:
            counts["natural"] += 1
            counts["blocked"] += int(bool(x["fail"]))
            counts["informed"] += int(bool(x["fail"] and x["hit"]))
        exp = row["experiment"]
        scores = exp["scores"]
        counts["steps"] += len(exp["trials"])
        for z in MATERIALS:
            old, new = [scores[g][z] for g in MATERIALS]
            counts[z + "_increase"] += int(new["gap"] > old["gap"])
            counts[z + "_equal"] += int(new["gap"] == old["gap"])
            counts[z + "_decrease"] += int(new["gap"] < old["gap"])
            counts[z + "_choice_change"] += int(new["choice"] != old["choice"])
            counts[z + "_menu_change"] += int(new["menu"] != old["menu"])
        iron = scores["iron"]["iron"]
        counts["prefer_pick"] += int(iron["gap"] > 0)
        counts["prefer_sword"] += int(iron["gap"] < 0)
        counts["switch_face"] += int(iron["gap"] != scores["iron"]["stone"]["gap"])
        counts["interaction"] += int(
            (iron["gap"] - scores["stone"]["iron"]["gap"])
            != (scores["iron"]["stone"]["gap"] - scores["stone"]["stone"]["gap"])
        )
        counts["control_change"] += int(
            exp["control"][PICK]["gap"] != exp["control"][SWORD]["gap"]
        )
        counts["first_" + iron["choice"]["kind"]] += 1
    return dict(counts)


def run(write):
    gate = prior_files()
    files = [
        Path(__file__),
        Path("docs") / ID / "protocol.md",
        Path("src/environments/mars_tech_v31.py"),
        Path("tests/test_mars_need_v33.py"),
        OPEN / "audit.json",
        PRE,
        base.SOURCE,
    ]
    config = dict(
        files={str(p): base.digest(p) for p in files},
        device="cpu",
        optimizer=None,
        workers=WORKERS,
        python=sys.version,
        roots=24,
        steps_per_snapshot=14,
    )
    OUT.mkdir(exist_ok=True)
    if write:
        base.publish(OUT / "design.json", config)
    assert config == base.load(OUT / "design.json")
    choices = {
        r["i"]: {x["t"]: x for x in r["choices"]}
        for r in base.load(PRE)["rows"]
        if r["arm"] == "persistent"
    }
    tasks = [(r, choices[r["i"]]) for r in gate["rows"] if r["arm"] == "persistent"]
    assert [r["i"] for r, _ in tasks] == list(range(24))
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = list(pool.map(work, tasks))
    maps = {}
    for r in rows:
        for x in r.get("experiment", {}).get("trials", []):
            assert maps.setdefault(x["seed"], x["map_sha"]) == x["map_sha"]
    older = (
        base.excluded()
        | set(gate["maps"])
        | set(base.load(base.OUT / "pilot" / "gate.json")["maps"])
    )
    stats = summarize(rows)
    assert len(set(maps.values())) == len(maps) == 5 * stats[
        "roots"
    ] and older.isdisjoint(maps.values())
    assert all(base.digest(Path(k)) == v for k, v in config["files"].items())
    result = json.loads(
        base.encode(
            dict(
                design=base.digest(OUT / "design.json"),
                stats=stats,
                rows=rows,
                maps=sorted(maps.values()),
            )
        )
    )
    if write:
        base.publish(OUT / "audit.json", result)
    assert result == base.load(OUT / "audit.json")
    print("OK", stats)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run(sys.argv[1:] == ["publish"])
