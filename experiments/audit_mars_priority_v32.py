"""Retrospective, evaluator-only native opportunity audit on locked v32 logs."""

import gzip
import json
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from mars import constants, objects
from experiments import mars_cold_v32 as c
from experiments.icml_v30_dev import life_for, seed_world
from experiments.stats_mars_icml_v25 import contrast
from src.skills.mars_cold_v32 import TARGETS, achieved

PICK = "manufacture/wood_pickaxe"
SWORD = "manufacture/wood_sword"
MATERIALS = ("stone", "coal")
ROOT = c.OUT / "open"
RESULT = c.OUT / "priority"
PLAN = Path("docs") / c.ID / "priority-plan.md"


def feasible(p, k):
    family, item = k.split("/")
    if family == "manufacture":
        nearby, _ = p.world.nearby(p.pos, 1)
        spec = constants.make[item]
        allowed = all(name in nearby for name in spec["nearby"])
    else:
        assert family == "place"
        spec = constants.place[item]
        z, obj = p.world[tuple(p.pos + p.facing)]
        allowed = not obj and z in spec["where"]
    return bool(
        allowed and all(p.inventory[name] >= n for name, n in spec["uses"].items())
    )


def opportunity(record, player, need):
    d = record["d"]
    menu = record["menu"]
    scores = {r[0]: r for r in menu["technology"]}
    k = d["tech"]
    ok = {z: feasible(player, z) for z in scores}
    shadow = menu["shadow"]
    pair = ok.get(PICK, False) and ok.get(SWORD, False)

    def pref(index):
        return (scores[PICK][index] > scores[SWORD][index]) - (
            scores[PICK][index] < scores[SWORD][index]
        )

    return dict(
        chosen=k,
        allowed=ok[k],
        size=len(ok),
        count=sum(ok.values()),
        need=sorted(need),
        pair=pair,
        full=pref(4) if pair else None,
        recent=pref(8) if pair else None,
        shadow=shadow,
        alternate=ok.get(shadow),
        eligible=[z for z in ok if ok[z]],
    )


def summarize(rows):
    counts = Counter()
    for r in rows:
        counts["choices"] += 1
        counts["allowed"] += int(r["allowed"])
        counts["expected"] += r["count"] / r["size"]
        if 0 < r["count"] < r["size"]:
            counts["mixed"] += 1
            counts["selected"] += int(r["allowed"])
            counts["uniform"] += r["count"] / r["size"]
            counts["recent_allowed"] += int(r["alternate"] or False)
            if r["alternate"] is not None and r["chosen"] != r["shadow"]:
                counts["switch"] += 1
                counts["gain"] += int(r["allowed"] and not r["alternate"])
                counts["loss"] += int(r["alternate"] and not r["allowed"])
        if r["pair"]:
            label = "need" if r["need"] else "other"
            counts[label] += 1
            choice = {PICK: "pick", SWORD: "sword"}.get(r["chosen"], "else")
            counts[label + "_" + choice] += 1
            for idx in ("full", "recent"):
                counts[label + "_" + idx + "_" + str(r[idx])] += 1
    counts["lift"] = counts["selected"] - counts["uniform"]
    return counts


def audit(row):
    i, m = row["i"], row["arm"]
    file = ROOT / f"{i}-{m}.gz"
    assert row["sha"] == c.digest(file)
    data = json.loads(gzip.decompress(file.read_bytes()))
    effects = {}
    failed = {}
    confirmed = {k: set() for k in MATERIALS}
    rows = []
    with tempfile.TemporaryDirectory(dir="tmp") as base:
        for j, l in enumerate(data["lives"]):
            ws = c.seeds("open", i, j)[0]
            assert l["seeds"][0] == ws
            seed_world(ws)
            world = life_for(
                False, Path(base) / str(j), ws, min(420, c.BUDGET - l["offset"]), True
            )
            assert world.initial == l["map_sha"] == row["maps"][j]
            o = world.observation()
            assert o == l["initial"]
            placed = set()
            need = set()
            for record in l["records"]:
                direct = record["d"]["kind"] == "tech_try"
                if direct:
                    assert len(record["events"]) == 1 and not o["sleeping"]
                    r = opportunity(record, world.env._player, need)
                    r.update(j=j, t=l["offset"] + world.steps + 1)
                    rows.append(r)
                for e in record["events"]:
                    a = e["request"]
                    if direct:
                        previous = world.env._player.achievements[a]
                        player = world.env._player
                        aimed = a in ("place_table", "place_furnace") and any(
                            isinstance(obj, objects.Arrow)
                            and tuple(obj.pos + obj.facing)
                            == tuple(player.pos + player.facing)
                            for obj in player.world.objects
                        )
                    b = world.act(a)
                    assert b == e["after"]
                    z = o["near"][o["facing"]]
                    site = tuple(c.shift(tuple(o["pos"]), o["facing"]))
                    if (
                        a == "place_stone"
                        and z != "stone"
                        and b["near"][o["facing"]] == "stone"
                    ):
                        placed.add(site)
                    if direct:
                        ok = achieved(*r["chosen"].split("/"), o, b)
                        native = world.env._player.achievements[a] - previous
                        assert native == int(r["allowed"]), (
                            m,
                            i,
                            j,
                            r,
                            a,
                            native,
                            o,
                            b,
                        )
                        if r["allowed"] != ok:
                            r["discrepancy"] = dict(
                                before=o, after=b, action=a, native=native
                            )
                            print(
                                "difference",
                                m,
                                i,
                                j,
                                r["t"],
                                a,
                                native,
                                o["near"][o["facing"]],
                                b["near"][o["facing"]],
                                b["dead"],
                                flush=True,
                            )
                            assert (
                                b["dead"]
                                or aimed
                                and b["near"][o["facing"]] == "path"
                                and native == 1
                            ), (m, i, j, r)
                        r["hit"] = ok
                    if (
                        not b["dead"]
                        and not o["sleeping"]
                        and b["pos"] == o["pos"]
                        and b["facing"] == o["facing"]
                    ):
                        if a in TARGETS and achieved(*TARGETS[a].split("/"), o, b):
                            effects.setdefault(TARGETS[a], set()).add(j)
                        if a == "do" and site not in placed:
                            for item in c.RESOURCES:
                                if achieved("acquire", item, o, b):
                                    effects.setdefault("acquire/" + item, set()).add(j)
                            if z in MATERIALS and o["inventory"][z] < 9:
                                hit = achieved("acquire", z, o, b)
                                pick = any(
                                    o["inventory"][k]
                                    for k in c.TOOLS
                                    if k.endswith("_pickaxe")
                                )
                                if not hit and not pick:
                                    need.add(z)
                                    failed.setdefault(z, j)
                                if hit and pick and z in failed:
                                    confirmed[z].add(j)
                                    need.discard(z)
                    o = b
            assert world.done and world.steps == l["steps"]
    stats = summarize(rows)
    stats.update(
        effects=len(effects),
        repeat=sum(len(v) >= 2 for v in effects.values()),
        prior=len(failed),
        contrast=sum(bool(v) for v in confirmed.values()),
        replicated=sum(len(v) >= 2 for v in confirmed.values()),
    )
    return dict(
        i=i,
        arm=m,
        stats=dict(stats),
        choices=rows,
        effects={k: sorted(v) for k, v in effects.items()},
        failed=failed,
        confirmed={k: sorted(v) for k, v in confirmed.items()},
    )


def run(write):
    assert __debug__
    a = c.load(ROOT / "audit.json")
    assert a["gate"] == c.digest(ROOT / "gate.json")
    gate = c.load(ROOT / "gate.json")
    assert gate["design"] == c.digest(ROOT / "design.json")
    assert all(
        c.digest(Path(p)) == h for p, h in c.load(ROOT / "design.json")["files"].items()
    )
    assert len(gate["rows"]) == 3 * c.N
    files = {
        str(p): c.digest(p)
        for p in (
            Path(__file__),
            PLAN,
            ROOT / "audit.json",
            Path(objects.__file__),
            c.SOURCE,
        )
    }
    with ProcessPoolExecutor(24) as pool:
        rows = list(pool.map(audit, gate["rows"]))
    for r, b in zip(rows, a["rows"], strict=True):
        assert (r["i"], r["arm"]) == (b["i"], b["arm"])
        assert (
            r["stats"]["choices"] == b["metrics"]["targets"]
            and sum(x["hit"] for x in r["choices"]) == b["metrics"]["success"]
        )
    groups = {m: [r["stats"] for r in rows if r["arm"] == m] for m in c.ARMS}
    totals = {
        m: {
            k: sum(x.get(k, 0) for x in groups[m])
            for k in sorted(set().union(*groups[m]))
        }
        for m in c.ARMS
    }
    pairs = {
        m: {
            k: contrast(
                [x[k] - y[k] for x, y in zip(groups[c.ARMS[0]], groups[m], strict=True)]
            )
            for k in ("repeat", "contrast", "replicated", "effects")
        }
        for m in c.ARMS[1:]
    }
    lifts = {m: contrast([r["lift"] for r in groups[m]]) for m in c.ARMS}
    output = dict(files=files, totals=totals, pairs=pairs, lifts=lifts, rows=rows)
    path = RESULT / "audit.json"
    if write:
        RESULT.mkdir(exist_ok=True)
        c.publish(path, output)
    assert c.load(path) == output
    print("OK priority", len(rows))


if __name__ == "__main__":
    run(sys.argv[1:] == ["publish"])
