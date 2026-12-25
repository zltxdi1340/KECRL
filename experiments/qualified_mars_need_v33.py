"""Post hoc challenge. Validate tool use and the consequences of both production choices."""

from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json, sys, tempfile, types
from pathlib import Path
from experiments import mars_need_v33 as v
from experiments.mars_need_v33 import base, OUT, ORE, PICK, SWORD, MATERIALS


def two_step_env(*args):
    assert args[3] == 1
    return v.bench.__globals__["life_for"](*args[:3], 2)


two_steps = types.FunctionType(
    v.bench.__code__, dict(v.bench.__globals__, life_for=two_step_env)
)


def test_call(a, x, kind):
    a.reset(a.j + 1)
    o = x["a"]
    a.evidence.select(o)
    free = deepcopy(a).choose(o, 1)
    [(category, k, r)] = [z for z in a.native.executable(o) if z[1] == ORE]
    assert category == kind and r.action == x["action"] == "do"
    d = dict(kind=kind, tech=k, actions=["do"], ref=r.ref)
    if kind == "tech_use":
        d["module"] = a.native.qualified[k].resolve(k, o).module_id
    a.update(o, d, [dict(request="do", action="do", after=x["b"])])
    e = a.native.events[-1]
    assert (e["key"], e["ok"], e["j"]) == (k, True, a.j)
    return dict(issued=d, free=free, event=e)


def branch(i, a, k):
    ws = 2141000000 + 100 * i + 8
    v.seed_world(ws)
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        life = two_steps(
            Path(folder) / "scene",
            ws,
            "iron",
            dict(wood=1, stone=1, wood_pickaxe=1, wood_sword=1),
            ["table"],
            i % 4,
        )
        o = life.observation()
        b = life.act("make_" + k.split("/")[1])
        assert v.achieved(*k.split("/"), o, b) and not life.done
        book = a.native.qualified[ORE]
        module = book.resolve(ORE, b)
        after = life.act("do")
        hit = v.achieved("acquire", "iron", b, after)
        assert (
            life.done and life.steps == 2 and hit == (k == PICK) == (module is not None)
        )
        if module:
            assert book.rules[ORE].passes(b, after)
        return dict(
            slot=8,
            seed=ws,
            map_sha=life.initial,
            a=o,
            b=b,
            after=after,
            hit=hit,
            available=module is not None,
        )


def work(task):
    row, choices, old = task
    a, info = v.prefix(row, choices)
    exp = old["experiment"]
    i = row["i"]
    assert json.loads(base.encode(info)) == {
        k: x for k, x in old.items() if k != "experiment"
    }
    actors = {}
    trials = []
    calls = []
    for face in MATERIALS:
        actor = deepcopy(a)
        for x in exp["trials"]:
            if x["slot"] < 3 and x["a"]["near"][x["a"]["facing"]] == face:
                v.inject(actor, x)
        assert actor.steps == a.steps + 3
        for slot in (5, 6, 7):
            tool = "stone_pickaxe" if face == "iron" else v.WOOD
            x = v.trial(i, slot, face, {tool: 1}, "do")
            trials.append(x)
            assert v.achieved("acquire", face, x["a"], x["b"])
            if face == "iron":
                calls.append(
                    test_call(actor, x, "tech_check" if slot < 7 else "tech_use")
                )
            else:
                v.inject(actor, x)
        assert actor.steps == a.steps + 6
        actors[face] = actor
    book = actors["iron"].native.qualified[ORE]
    assert ORE not in actors["stone"].native.qualified
    for x in exp["trials"]:
        o = x["a"]
        if x["slot"] < 3 and o["near"][o["facing"]] == "iron":
            assert (book.resolve(ORE, o) is not None) == bool(
                o["inventory"]["stone_pickaxe"]
            )
    pair = {k: branch(i, actors["iron"], k) for k in v.PAIR}
    assert pair[PICK]["a"] == pair[SWORD]["a"]
    stone = v.trial(
        i, 8, "stone", dict(wood=1, stone=1, wood_pickaxe=1, wood_sword=1), "do", True
    )
    assert v.achieved("acquire", "stone", stone["a"], stone["b"])
    trials.extend([stone, *pair.values()])
    states = {"stone": stone["a"], "iron": pair[PICK]["a"]}
    scores = {
        g: {z: v.readout(actor, o, i) for z, o in states.items()}
        for g, actor in actors.items()
    }
    return dict(i=i, trials=trials, calls=calls, scores=scores)


def run(write):
    gate = v.prior_files()
    assert (
        base.digest(OUT / "audit.json")
        == "f314e9721492b211af34e74df31d4832ff87375de6760dd2c4b4aa00aa9e0509"
    )
    old = base.load(OUT / "audit.json")
    assert old["design"] == base.digest(OUT / "design.json")
    assert all(
        base.digest(Path(k)) == h
        for k, h in base.load(OUT / "design.json")["files"].items()
    )
    strict = {r["i"]: r for r in old["rows"] if r["snapshot"]}
    choices = {
        r["i"]: {x["t"]: x for x in r["choices"]}
        for r in base.load(v.PRE)["rows"]
        if r["arm"] == "persistent"
    }
    tasks = [
        (r, choices[r["i"]], strict[r["i"]])
        for r in gate["rows"]
        if r["arm"] == "persistent" and r["i"] in strict
    ]
    assert len(tasks) == len(strict) == 9
    files = {
        str(p): base.digest(p)
        for p in (
            Path(__file__),
            Path("docs") / v.ID / "qualified.md",
            OUT / "audit.json",
        )
    }
    with ProcessPoolExecutor(9) as pool:
        rows = list(pool.map(work, tasks))
    past = (
        base.excluded()
        | set(old["maps"])
        | set(gate["maps"])
        | set(base.load(base.OUT / "pilot" / "gate.json")["maps"])
    )
    maps = {}
    for r in rows:
        for x in r["trials"]:
            assert maps.setdefault(x["seed"], x["map_sha"]) == x["map_sha"]
    assert len(maps) == len(set(maps.values())) == 36 and past.isdisjoint(maps.values())
    result = json.loads(
        base.encode(dict(rows=rows, files=files, maps=sorted(maps.values()), steps=99))
    )
    path = OUT / "qualified.json"
    if write:
        base.publish(path, result)
    assert base.load(path) == result
    print("OK", len(rows))


if __name__ == "__main__":
    run(sys.argv[1:] == ["publish"])
