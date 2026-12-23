"""Reconstruct v5 from action ledgers, independently of Mars or Torch."""

import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from experiments.mars_evolve_choice_v5 import POLICIES, replay


def read(path):
    return json.loads(path.read_text())


def train_audit(rows, ck, r):
    q = [[0.0] * 4 for _ in range(6)]
    updates = 0
    assert len(rows) == 64
    for i in range(65):
        if i in (0, 4, 16, 64):
            assert q == read(ck / f"{r}-{i}.json")
        if i == 64:
            break
        rec = rows[i]
        first = int(i % 2 == 0)
        assert len(rec["actions"]) == first + rec["recovery"]
        assert rec["recovery"] == len(rec["states"])
        state = 3 if first else 1
        for j, s in enumerate(rec["states"]):
            assert state == s
            a = ("noop", "do", "place_stone", "make_wood_pickaxe").index(
                rec["actions"][first + j]
            )
            wood, stone, _, _ = rec["inventory"][first + j]
            if a == 2 and state < 4 and state % 2 == 1:
                state = 4 + int(stone > 0)
            elif a == 1 and state >= 4:
                state = 2 + int(stone > 0)
            last = wood or j == 3
            assert bool(last) == (j + 1 == len(rec["states"]))
            y = float(wood) - 0.02 + (0 if last else 0.9 * max(q[state]))
            q[s][a] += 0.3 * (y - q[s][a])
            updates += 1
    return updates


def audit(rec, item, contact_only=False):
    acts = rec["actions"]
    assert len(acts) == len(rec["inventory"]) <= 9
    x = y = 0
    dx, dy = 0, 1
    hit = False
    moves = dict(
        move_left=(-1, 0), move_right=(1, 0), move_up=(0, -1), move_down=(0, 1)
    )
    for a, inv in zip(acts, rec["inventory"]):
        if a in moves:
            dx, dy = moves[a]
            x, y = x + dx, y + dy
        if a == "do" and [x + dx, y + dy] == item["board"][0]:
            hit = contact_only or (inv[2] == 1 and inv[3] == 1)
    assert hit == rec["success"]
    if "first_wood" in rec:
        assert rec["first"] == (
            int(rec["inventory"][0][0] > 0) if item["mine"] else None
        )
        assert rec["first_wood"] == int(bool(rec["first"]))
    if "recovery" in rec:
        assert 0 <= rec["recovery"] <= 4


def add(table, key, rec):
    s = table[key]
    s["n"] += 1
    s["steps"] += len(rec["actions"])
    s["wins"] += int(rec["success"])
    s["fail_steps"] += len(rec["actions"]) * int(not rec["success"])
    s["wood"] += int(any(inv[0] for inv in rec["inventory"]))
    s["contacts"] += int(rec.get("contact", False))


def scores(log):
    c = Counter()
    for i, t in enumerate(log):
        period = "pre" if i < 96 else "post"
        for label in [period, period + ("_wet" if t["wood"] else "_dry"), "all"]:
            c[label + "_n"] += 1
            c[label] += t["y"]
            c[label + "_B"] += int(t["route"] == "B")
            c[label + "_steps"] += t["steps"]
            c[label + "_fail_steps"] += t["steps"] * (1 - t["y"])
    return c


def analyze(base, ck):
    dev = base / "dev"
    ids = read(dev / "ids.json")
    tr = read(dev / "train.json")
    assert set(ids) == set(tr) == set(map(str, range(3211, 3219)))
    agg = defaultdict(Counter)
    flows = defaultdict(Counter)
    random_runs = defaultdict(Counter)
    logs = {}
    roots = {}
    seen = set()
    for r, roles in ids.items():
        t = tr[r]
        root = roots[r] = {}
        for i, h in t["saves"].items():
            assert sha256((ck / f"{r}-{i}.json").read_bytes()).hexdigest() == h
        root["updates"] = train_audit(t["training"], ck, r)
        root["checks"] = sum(rec["reason"] == "wood" for rec in t["check"])
        assert t["approved"] == (root["checks"] >= 16)
        assert all(sum(x["success"] for x in t["qual"][a]) >= 18 for a in ("old", "C"))
        for group, records, role in [
            ("training", t["training"], "train"),
            ("check", t["check"], "check"),
            ("qualB", t["qual"]["old"], "qual"),
            ("qualC", t["qual"]["C"], "qual"),
        ]:
            for rec, item in zip(records, roles[role], strict=True):
                audit(rec, item)
                if role in ("train", "check"):
                    assert (rec["reason"] == "wood") == bool(rec["inventory"][-1][0])
                    rec = dict(rec, success=rec["reason"] == "wood")
                add(agg, group, rec)
        panel = read(dev / f"panel-{r}.json")
        for item, cell in zip(
            [i for block in roles["panel"] for i in block], panel, strict=True
        ):
            case = item["case"]
            assert len({x["initial"] for x in cell.values()}) == 1
            for arm, rec in cell.items():
                audit(rec, item, arm == "A")
                key = case + "/" + arm
                add(agg, key, rec)
                add(agg, "panel", rec)
                root[key] = root.get(key, 0) + int(rec["success"])
                if arm != "A" and case == "base" and rec["first"] == 0:
                    add(agg, "rescue/" + arm, rec)
            add(agg, case + "/gated", cell["q64" if t["approved"] else "old"])
        rows = read(dev / f"flow-{r}.json")
        assert len(rows) == 192
        for i, (item, cell) in enumerate(zip(roles["flow"], rows, strict=True)):
            assert len({x["initial"] for x in cell.values()}) == 1
            for arm, rec in cell.items():
                audit(rec, item, arm == "A")
                add(agg, "flow", rec)
            if item["mine"]:
                assert cell["B"]["inventory"][0] == cell["C"]["inventory"][0]
            if i >= 96 and not cell["B"]["first_wood"]:
                add(agg, "available_B", cell["B"])
        logs[r] = {}
        for name in POLICIES:
            log = replay(rows, roles["binding"], name, 820000 + int(r))
            logs[r][name] = log
            summary = scores(log)
            flows[name].update(summary)
            root[name] = summary
            for j in range(100 if name in POLICIES[2:] else 0):
                random_runs[name].update(
                    scores(
                        replay(rows, roles["binding"], name, 830000 + int(r) + j * 100)
                    )
                )
        probes = read(base / "probe" / f"{r}.json")
        turns = read(base / "turn" / f"{r}.json")
        for before, after in zip(probes, turns, strict=True):
            item = after["item"]
            assert before["item"] == item
            seen.add(item["seed"])
            for kind, cell in [
                ("probe", before["results"]),
                ("turn", after["results"]),
            ]:
                for arm, rec in cell.items():
                    audit(rec, item)
                    if not arm.startswith("skip_M"):
                        assert rec == before["results"][arm]
                    add(agg, kind, rec)
                    add(agg, kind + "/" + arm, rec)
                    root[kind + "/" + arm] = root.get(kind + "/" + arm, 0) + int(
                        rec["success"]
                    )
        for role in ("train", "qual", "check", "flow", "panel"):
            for row in roles[role]:
                seen.add((row[0] if role == "panel" else row)["seed"])
    assert len(seen) == 8 * (64 + 24 + 32 + 192 + 24 + 24)
    return (
        dict(aggregate=agg, roots=roots, flow=flows, repeated_totals=random_runs),
        logs,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    base, ck = map(Path, sys.argv[1:3])
    summary, logs = analyze(base, ck)
    for path, val in zip(sys.argv[3:], (summary, logs), strict=True):
        with Path(path).open("x") as f:
            json.dump(val, f, sort_keys=True)
