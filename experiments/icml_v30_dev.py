"""Paired development diagnostics, disjoint from the confirmatory roles."""

import gzip, json, sys, tempfile, time
from pathlib import Path
from hashlib import sha256
from concurrent.futures import ProcessPoolExecutor
from experiments import icml_final_v29 as v
from experiments.icml_final_v29 import (
    LIMIT,
    KEY,
    PANELS,
    aligned,
    seed_world,
    life_for,
    effective,
    load,
    encode,
    digest,
    publish,
    validate,
    export,
    audit_moves,
    Recheck,
)
from src.knowledge.mars_return_v18 import CHANNELS

OUT = Path("results/icml-v30-20261225/dev")
MODES = ("u", "count", "quota_u", "quota_count")
N = 24


def seeds(stage, i, j):
    assert 0 <= i < 100 and 0 <= j < 4200
    b = ("diagnosis", "pilot", "online", "panel").index(stage) * 1000000 + i * 10000
    return 2130000000 + b + j, 190000000 + b, 200000000 + b + j


def execute(folder, stage, i, agent, budget=4200, fast=True):
    craft = False
    j = 0
    while agent.steps < budget:
        ws, cs, ps = seeds(stage, i, j)
        seed_world(ws)
        life = life_for(
            craft, folder / str(j), ws, min(LIMIT, budget - agent.steps), fast
        )
        agent.reset(j)
        agent.rng.seed(ps)
        obs = initial = life.observation()
        records = []
        offset = agent.steps
        while not life.done:
            before = obs
            d = agent.choose(obs, min(LIMIT - life.steps, budget - agent.steps))
            events = []
            while len(events) < len(d["actions"]) or obs["sleeping"]:
                a = "noop" if obs["sleeping"] else d["actions"][len(events)]
                if d["kind"] == "probe" and a == "do" and not aligned(j, obs, d):
                    assert events
                    d["aborted"] = True
                    break
                actual = effective(obs, a)
                obs = life.act(a)
                events.append(dict(request=a, action=actual, after=obs))
                if life.done:
                    break
            result = agent.update(before, d, events)
            records.append(dict(d=d, menu=agent.menu, events=events, result=result))
        assert life.steps == agent.steps - offset and agent.steps <= budget
        yield dict(
            j=j,
            seeds=[ws, cs, ps],
            steps=life.steps,
            initial=initial,
            records=records,
            map_sha=life.initial,
            offset=offset,
            evidence=agent.evidence.history,
        )
        agent.evidence.history = []
        j += 1


def cases(folder, stage, i):
    for rep in range(4):
        for n, tile in enumerate(PANELS["B"]):
            for k, op in enumerate(("move", "do")):
                j = 100 * rep + 2 * n + k
                ws = seeds(stage, i, j)[0]
                seed_world(ws)
                life = life_for(False, folder / str(j), ws, 1)
                player = life.env._player
                world = life.env._world
                pos = player.pos + player.facing
                _, obj = world[pos]
                if obj is not None:
                    world.remove(obj)
                world[pos] = tile
                player.inventory["drink"] = 6
                if stage == "panel":
                    life.info.update(
                        inventory=player.inventory.copy(), semantic=life.env._sem_view()
                    )
                o = life.observation()
                assert o["near"][o["facing"]] == tile
                z = life.act("do" if op == "do" else "move_" + o["facing"])
                field = KEY[tile][0] if op == "do" else "reach"
                y = (
                    z["inventory"][field] > o["inventory"][field]
                    if op == "do"
                    else z["pos"] != o["pos"] and not z["dead"]
                )
                yield dict(
                    j=j,
                    seed=ws,
                    kind=op,
                    tile=tile,
                    field=field,
                    y=int(y),
                    before=o,
                    after=z,
                    map_sha=life.initial,
                )


class Inspect(Recheck):
    def __init__(self, i, m):
        super().__init__(seeds("diagnosis", i, 0)[1], "cold", {}, {})
        self.rule = "count_joint" if m.endswith("count") else "joint"
        self.quota = m.startswith("quota")
        self.spent = 0

    def rank(self, hard, left):
        win = super().rank(hard, left)
        opts = [x for x in hard if x["kind"] == "probe"]
        if opts:
            self.menu["offers"] = [
                [
                    x["direction"],
                    x["tile"],
                    len(x["actions"]),
                    *self.evidence.uncertainty("do", x["tile"]),
                ]
                for x in opts
            ]
            self.menu["outside"] = max(
                [0.0] + [x["score"] for x in hard if x["kind"] != "probe"]
            )
        if self.quota and win["kind"] != "check":
            possible = [x for x in opts if len(x["actions"]) + self.spent <= 48]
            if possible:
                return max(possible, key=lambda x: x["score"])
            if win["kind"] == "probe":
                return max(
                    [dict(kind="wait", actions=["noop"], score=0.0)]
                    + [x for x in hard if x["kind"] != "probe"],
                    key=lambda x: x["score"],
                )
        return win

    def update(self, before, d, events):
        if d["kind"] == "probe":
            self.spent += len(events)
        return super().update(before, d, events)


def save(i, m, ds):
    p = OUT / f"{i}-{m}.gz"
    raw = encode(ds)
    if not p.exists():
        with p.open("xb") as f:
            f.write(gzip.compress(raw, mtime=0, compresslevel=1))
    assert gzip.decompress(p.read_bytes()) == raw
    publish(
        p.with_suffix(".json"),
        dict(
            sha=digest(p),
            maps=[d["map_sha"] for d in ds],
            steps=sum(d.get("steps", 1) for d in ds),
        ),
    )


def read(i, m):
    p = OUT / f"{i}-{m}.gz"
    assert load(p.with_suffix(".json"))["sha"] == digest(p)
    return json.loads(gzip.decompress(p.read_bytes()))


def job(t):
    i, m = t
    start = time.time()
    with tempfile.TemporaryDirectory(dir="tmp") as folder:
        if m == "panel":
            ds = list(cases(Path(folder), "panel", 64 + i))
        else:
            a = Inspect(i, m)
            ds = list(execute(Path(folder), "diagnosis", i, a))
            stats, _ = validate(ds, {}, 4200)
            audit_moves(ds, {}, "full")
            assert stats["probe"] == a.spent
        save(i, m, ds)
        print(i, m, round(time.time() - start, 1), flush=True)


if __name__ == "__main__":
    assert __debug__
    v.check_lock()
    OUT.mkdir(parents=True, exist_ok=True)
    publish(
        OUT / "design.json",
        dict(
            n=N,
            code=digest(Path(__file__)),
            python=sys.version,
            device="cpu",
            workers=24,
            protocol=digest(Path("docs") / OUT.parent.name / "development.md"),
        ),
    )
    with ProcessPoolExecutor(24) as pool:
        list(pool.map(job, [(i, m) for m in (*MODES, "panel") for i in range(N)]))
