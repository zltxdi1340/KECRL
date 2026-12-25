"""Delayed-choice sensitivity following the qualified v33 diagnostic."""

import json, sys, tempfile, types
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path
from experiments import mars_need_v33 as v, qualified_mars_need_v33 as q
from experiments.mars_need_v33 import base, OUT, MATERIALS, PICK, SWORD
from src.environments.mars_life_v19 import effective

LIMIT = 32


def longer(*args):
    assert args[3] == 1
    return v.bench.__globals__["life_for"](*args[:3], LIMIT)


scene = types.FunctionType(v.bench.__code__, dict(v.bench.__globals__, life_for=longer))


def rollout(actor, i, face):
    a = deepcopy(actor)
    a.reset(a.j + 1)
    a.rng.seed(390000000 + i)
    ws = 2141000000 + 100 * i + 9
    v.seed_world(ws)
    start = a.steps
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        life = scene(
            Path(folder) / "scene",
            ws,
            face,
            dict(wood=1, stone=1, wood_pickaxe=1, wood_sword=1),
            ["table"],
            i % 4,
        )
        initial = o = life.observation()
        records = []
        tried = {}
        made = {}
        iron = []
        while not life.done:
            d = a.choose(o, LIMIT - life.steps)
            before = o
            events = []
            if d["kind"] == "tech_try" and d["tech"] in v.PAIR:
                tried.setdefault(d["tech"], life.steps + 1)
            while len(events) < len(d["actions"]) or o["sleeping"]:
                act = "noop" if o["sleeping"] else d["actions"][len(events)]
                if (
                    d["kind"] == "probe"
                    and act == "do"
                    and not base.v.original.aligned(a.j, o, d)
                ):
                    assert events
                    d["aborted"] = True
                    break
                b = life.act(act)
                events.append(dict(request=act, action=effective(o, act), after=b))
                for k in v.PAIR:
                    if act == "make_" + k.split("/")[1] and v.achieved(
                        *k.split("/"), o, b
                    ):
                        made.setdefault(k, life.steps)
                if act == "do" and v.achieved("acquire", "iron", o, b):
                    iron.append(life.steps)
                o = b
                if life.done:
                    break
            result = a.update(before, d, events)
            records.append(dict(d=d, menu=a.menu, events=events, result=result))
        assert life.steps == a.steps - start and (life.steps == LIMIT or o["dead"])
        return dict(
            initial=initial,
            records=records,
            map_sha=life.initial,
            tried=tried,
            made=made,
            iron=iron,
            steps=life.steps,
            dead=o["dead"],
        )


def work(task):
    row, choices, old, strict = task
    actor, info = v.prefix(row, choices)
    i = row["i"]
    assert json.loads(base.encode(info)) == {
        k: x for k, x in old.items() if k != "experiment"
    }
    groups = {}
    for face in MATERIALS:
        a = deepcopy(actor)
        history = old["experiment"]["trials"] + strict["trials"]
        for x in history:
            slot = x["slot"]
            if slot in (3, 4, 8) or x["a"]["near"][x["a"]["facing"]] != face:
                continue
            if slot < 3 or face == "stone":
                v.inject(a, x)
            else:
                call = q.test_call(a, x, "tech_check" if slot < 7 else "tech_use")
                assert base.encode(call) == base.encode(strict["calls"][slot - 5])
        assert a.steps == actor.steps + 6
        groups[face] = {z: rollout(a, i, z) for z in MATERIALS}
    for z in MATERIALS:
        assert groups["stone"][z]["initial"] == groups["iron"][z]["initial"]
    return dict(i=i, groups=groups)


def actions(trace):
    return [(e["request"], e["after"]) for r in trace["records"] for e in r["events"]]


def run(write):
    gate = v.prior_files()
    config = base.load(OUT / "design.json")
    assert all(base.digest(Path(k)) == h for k, h in config["files"].items())
    path = OUT / "qualified.json"
    assert (
        base.digest(path)
        == "9f5caa915de46db9555dcffa9375b1333d89d947d024dab25c0e20ef032bf8c0"
    )
    qualified = base.load(path)
    assert all(base.digest(Path(k)) == h for k, h in qualified["files"].items())
    strict = {r["i"]: r for r in qualified["rows"]}
    first = base.load(OUT / "audit.json")
    old = {r["i"]: r for r in first["rows"]}
    choices = {
        r["i"]: {x["t"]: x for x in r["choices"]}
        for r in base.load(v.PRE)["rows"]
        if r["arm"] == "persistent"
    }
    tasks = [
        (r, choices[r["i"]], old[r["i"]], strict[r["i"]])
        for r in gate["rows"]
        if r["arm"] == "persistent" and r["i"] in strict
    ]
    assert len(tasks) == 9
    with ProcessPoolExecutor(9) as pool:
        rows = list(pool.map(work, tasks))
    past = (
        base.excluded()
        | set(first["maps"])
        | set(qualified["maps"])
        | set(gate["maps"])
        | set(base.load(base.OUT / "pilot" / "gate.json")["maps"])
    )
    maps = {}
    stats = {}
    for r in rows:
        for group in r["groups"].values():
            for x in group.values():
                assert maps.setdefault(r["i"], x["map_sha"]) == x["map_sha"]
    assert len(set(maps.values())) == 9 and past.isdisjoint(maps.values())
    for face in MATERIALS:
        stats[face] = {
            "identical": sum(
                actions(r["groups"]["iron"][face])
                == actions(r["groups"]["stone"][face])
                for r in rows
            )
        }
        for g in MATERIALS:
            trials = [r["groups"][g][face] for r in rows]
            stats[face][g] = dict(
                steps=sum(x["steps"] for x in trials),
                dead=sum(x["dead"] for x in trials),
                pick_first=sum(
                    x["tried"].get(PICK, 99) < x["tried"].get(SWORD, 99) for x in trials
                ),
                sword_first=sum(
                    x["tried"].get(SWORD, 99) < x["tried"].get(PICK, 99) for x in trials
                ),
                pick=sum(PICK in x["made"] for x in trials),
                sword=sum(SWORD in x["made"] for x in trials),
                iron=sum(bool(x["iron"]) for x in trials),
            )
    files = {
        str(p): base.digest(p)
        for p in (Path(__file__), Path("docs") / v.ID / "rollout.md", path)
    }
    result = json.loads(
        base.encode(
            dict(rows=rows, files=files, maps=sorted(maps.values()), stats=stats)
        )
    )
    path = OUT / "rollout.json"
    if write:
        base.publish(path, result)
    assert base.load(path) == result
    print("OK", stats)


if __name__ == "__main__":
    run(sys.argv[1:] == ["publish"])
