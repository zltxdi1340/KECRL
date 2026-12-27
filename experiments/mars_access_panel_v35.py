"""A separate, controlled tool-by-mineral readout from fixed v35 trajectories."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
import sys
import time

from experiments import mars_access_v35 as x
from experiments.icml_v30_dev import seed_world, life_for

v = x.v
OUT = x.OUT / "panel"
MINERALS = x.raw.MINERALS
TOOLS = ("none", "wood_pickaxe", "stone_pickaxe", "iron_pickaxe")
CELLS = [(z, t) for z in MINERALS for t in TOOLS]
PROTOCOL = "0a47d9567973fbd6c79899a8ea52f176f74dc537534e10b9b58716c59cbeca38"
AUDIT = "0957f1dbdf2ade03e1e3264477d96f5964518851232d55e9dd454da1f1e72bc9"


def cases(i):
    base = 2143900000 if i == -1 else 2144000000 + 10000 * i
    rows = []
    with TemporaryDirectory(dir="tmp") as scratch:
        for k, (z, t) in enumerate(CELLS):
            for rep in range(4):
                ws = base + k * 4 + rep
                seed_world(ws)
                life = life_for(False, Path(scratch) / str(ws), ws, 1)
                player = life.env._player
                world = life.env._world
                pos = player.pos + player.facing
                _, obj = world[pos]
                if obj is not None:
                    world.remove(obj)
                world[pos] = z
                assert not any(player.inventory[u] for u in TOOLS[1:])
                if t != "none":
                    player.inventory[t] = 1
                life.info.update(
                    inventory=player.inventory.copy(), semantic=life.env._sem_view()
                )
                o = life.observation()
                assert (
                    o["near"][o["facing"]] == z
                    and tool(o) == t
                    and o["inventory"][z] == 0
                )
                b = life.act("do")
                y = event(o, b, "do", set())
                assert y and y[:2] == (z, t) and life.steps == 1
                rows.append(
                    dict(
                        i=i,
                        seed=ws,
                        map_sha=life.initial,
                        z=z,
                        t=t,
                        y=y[2],
                        before=o,
                        after=b,
                    )
                )
    return rows


def tool(o):
    held = [k for k in TOOLS[1:] if o["inventory"][k]]
    return held[0] if len(held) == 1 else (None if held else "none")


def event(o, b, act, placed):
    d = o["facing"]
    z = o["near"][d]
    target = tuple(p + q for p, q in zip(o["pos"], x.raw.DIRECTIONS[d]))
    if act == "place_stone" and z != "stone" and b["near"][d] == "stone":
        placed.add(target)
    if (
        act != "do"
        or z not in MINERALS
        or target in placed
        or o["inventory"][z] >= 9
        or o["dead"]
        or b["dead"]
        or o["sleeping"]
        or o["pos"] != b["pos"]
        or d != b["facing"]
    ):
        return
    t = tool(o)
    if t is not None:
        delta = b["inventory"][z] - o["inventory"][z]
        assert delta in (0, 1)
        return z, t, delta


def observations(data):
    counts = Counter()
    for life in data["lives"]:
        o = life["initial"]
        placed = set()
        for r in life["records"]:
            for e in r["events"]:
                b = e["after"]
                row = event(o, b, e["request"], placed)
                if row:
                    counts[row] += 1
                o = b
    return counts


def predict(counts, z, t):
    tools = TOOLS if t is None else [t]
    h = sum(counts[z, u, 1] for u in tools)
    return (1 + h) / (2 + h + sum(counts[z, u, 0] for u in tools))


def decode(rows):
    prefix, *branches = rows
    prev = observations(x.read("open", prefix))
    results = {}
    for r in branches:
        n = prev + observations(x.read("open", r))
        results[r["arm"]] = [
            dict(
                z=z,
                t=t,
                n=n[z, t, 0] + n[z, t, 1],
                h=n[z, t, 1],
                conditional=predict(n, z, t),
                pooled=predict(n, z, None),
            )
            for z, t in CELLS
        ]
    return results


def evaluate(predictions, panel):
    assert len(panel) == len(predictions) == 40
    rows = []
    for i, (preds, labels) in enumerate(zip(predictions, panel)):
        assert len(labels) == 64 and tuple(preds) == x.ARMS
        out = {}
        for arm, cells in preds.items():
            assert [(c["z"], c["t"]) for c in cells] == CELLS
            scores = {}
            for name in ("conditional", "pooled"):
                errors = []
                for j, label in enumerate(labels):
                    z, t = CELLS[j // 4]
                    assert (label["i"], label["z"], label["t"]) == (i, z, t)
                    errors.append((cells[j // 4][name] - label["y"]) ** 2)
                scores[name] = mean(errors)
                scores[name + "_bare"] = mean(
                    e for j, e in enumerate(errors) if j // 4 % 4 == 0
                )
                scores[name + "_held"] = mean(
                    e for j, e in enumerate(errors) if j // 4 % 4
                )
                scores[name + "_cells"] = [
                    mean(errors[j : j + 4]) for j in range(0, 64, 4)
                ]
            out[arm] = scores
        rows.append(out)
    keys = [k for k in rows[0]["full"] if not k.endswith("_cells")]
    diffs = {k: [r["no_reuse"][k] - r["full"][k] for r in rows] for k in keys}
    diffs["interaction"] = [
        c - p for c, p in zip(diffs["conditional"], diffs["pooled"])
    ]
    return dict(
        rows=rows,
        means={a: {k: mean(r[a][k] for r in rows) for k in keys} for a in x.ARMS},
        effects={k: x.contrast(d) for k, d in diffs.items()},
    )


def run(mode):
    if not __debug__ or mode not in ("run", "replay", "check"):
        raise ValueError("requires assertions and run, replay or check")
    start = time.monotonic()
    src = x.OUT / "open"
    proto = Path("docs") / x.ID / "panel.md"
    assert v.digest(proto) == PROTOCOL
    assert v.load(src / "design.json") == x.design("open")
    assert v.digest(src / "audit.json") == AUDIT
    assert v.load(src / "audit.json")["gate"] == v.digest(src / "gate.json")
    gate = v.load(src / "gate.json")
    assert gate["design"] == v.digest(src / "design.json")
    assert gate["maps"] == x.maps_for("open", gate["rows"])
    if mode == "run":
        OUT.mkdir(parents=True, exist_ok=True)

    def record(name, data):
        path = OUT / (name + ".json")
        if mode == "run":
            v.publish(path, data)
        assert v.load(path) == data
        return v.digest(path)

    design = record(
        "design",
        dict(
            audit=AUDIT,
            protocol=PROTOCOL,
            source=v.digest(Path(__file__)),
            workers=12,
            pilot=64,
            steps=2560,
            python=sys.executable,
        ),
    )
    exclude = x.exclude("open") | set(gate["maps"])

    def maps(groups):
        hashes = [r["map_sha"] for group in groups for r in group]
        assert len(set(hashes)) == len(hashes) == 64 * len(
            groups
        ) and exclude.isdisjoint(hashes)
        exclude.update(hashes)

    with ProcessPoolExecutor(12) as pool:
        n = len(x.ARMS) + 1
        preds = list(
            pool.map(
                decode,
                [gate["rows"][i : i + n] for i in range(0, len(gate["rows"]), n)],
            )
        )
        frozen = record("predictions", preds)
        pilot = cases(-1) if mode != "check" else v.load(OUT / "pilot.json")
        maps([pilot])
        pre = record("pilot", pilot)
        labels = (
            list(pool.map(cases, range(40)))
            if mode != "check"
            else v.load(OUT / "labels.json")
        )
        maps(labels)
        tests = record("labels", labels)
    result = evaluate(preds, labels)
    sha = record(
        "summary",
        dict(design=design, predictions=frozen, pilot=pre, labels=tests, **result),
    )
    print(
        "OK",
        mode,
        sha,
        "elapsed_s",
        time.monotonic() - start,
        result["means"],
        result["effects"],
    )


if __name__ == "__main__":
    run(sys.argv[1])
