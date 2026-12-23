"""Public budget solver and counterfactual replay. No access to Mars or hidden world at choice."""

from collections import defaultdict, Counter, deque
from statistics import mean
from pathlib import Path
import json
import sys

DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
ROOTS = tuple(str(n) for n in range(3211, 3219))
LEARN = ("pool", "front", "history")
SETS = {
    "A": "A",
    "B": "AB",
    "C": "AC",
    "P": "AP",
    "stop": "AB",
    "switch": "ABC",
    **{k: "ABC" for k in LEARN},
}
PRICES = (0.0025, 0.005, 0.01)


def shift(p, a):
    return tuple(x + y for x, y in zip(p, DIRECTIONS[a]))


def public(item):
    sand, t, f = map(tuple, item["board"])
    w = tuple((a + b) // 2 for a, b in zip(t, f))
    near = tuple((x > 0) - (x < 0) for x in sand)
    near = tuple(a - b for a, b in zip(sand, near))
    trees = frozenset(map(tuple, item["trees"]))
    return sand, w, near, trees, trees | {sand, t, f}


def distance(p, q, blocked):
    if p in blocked or q in blocked or max(map(abs, q)) > 4:
        return 99
    queue = deque([(p, 0)])
    seen = {p}
    while queue:
        u, n = queue.popleft()
        if u == q:
            return n
        for a in range(4):
            v = shift(u, a)
            if v not in blocked and v not in seen and max(map(abs, v)) <= 4:
                seen.add(v)
                queue.append((v, n + 1))
    return 99


def solve(item, k):
    # Decompose into reach-workshop, craft, reach two squares out, orient and act.
    sand, w, near, trees, blocked = public(item)
    if k == "C":
        blocked = blocked | {near}
    via = distance((0, 0), w, blocked)
    best = 99
    for a, d in enumerate(DIRECTIONS):
        if k == "C" and sum(x * y for x, y in zip(sand, d)):
            continue
        end = shift(sand, a)
        if end in blocked or max(map(abs, end)) > 4:
            continue
        before = shift(end, a)
        best = min(best, via + distance(w, before, blocked) + 3)
    return best if best <= 9 else None


def audit(item, k, row):
    sand, w, near, trees, blocked = public(item)
    seq = row["actions"]
    assert len(seq) == len(row["stocks"]) <= 9
    if k in ("C", "P"):
        assert row["calls"] == 0 and (len(seq) or None) == solve(item, k)
    if not seq:
        assert k in ("C", "P") and row["reason"] == "unavailable" and row["y"] is None
        return
    p, f = (0, 0), 3
    picked = False
    valid = False
    if k == "A":
        assert row["calls"] == len(seq)
    if k == "B":
        j = seq.index(4)
        assert seq[j + 1 : 2 * j + 1] == [a ^ 1 for a in seq[:j][::-1]]
        assert row["calls"] == len(seq) - 2 * j - 1 > 0
    for i, (a, (wood, pick, y)) in enumerate(zip(seq, row["stocks"])):
        assert a in range(6)
        if a < 4:
            f = a
            p = shift(p, a)
            assert p not in blocked and max(map(abs, p)) <= 4
            if k == "C":
                assert p != near
        elif a == 4:
            if k != "A" and p == w and not picked:
                picked = True
            else:
                assert i == len(seq) - 1 and row["reason"] == "invalid_craft"
        else:
            assert i == len(seq) - 1
            valid = shift(p, f) == sand and picked == (k != "A")
            if k == "C":
                assert sum(a * b for a, b in zip(DIRECTIONS[f], sand)) == 0
        if a < 4 or valid or (a == 4 and picked):
            assert [wood, pick] == [1 - int(picked), int(picked)]
    assert valid == (row["reason"] == "valid") and row["y"] == (y if valid else None)
    assert len(seq) == 9 or seq[-1] in (4, 5)


def load(src, prepared=False):
    ids = json.loads((src / "ids.json").read_text())
    assert set(ids) == set(ROOTS)
    parts = defaultdict(dict)
    signatures = {}
    seeds = {}
    for r, roles in ids.items():
        for role, items in roles.items():
            assert len(items) == (96 if role == "test" else 24)
            for i, it in enumerate(items):
                sh = tuple(it["shape"])
                assert signatures.setdefault(sh, role) == role
                group = (r, role, i if role == "qual" else i // 4)
                assert it["z"] == (0 if role == "qual" else i % 4)
                for offset in range(3):
                    assert seeds.setdefault(it["seed"] + offset, group) == group
                if role != "qual":
                    base = items[4 * (i // 4)]
                    assert all(
                        base[k] == it[k]
                        for k in ("world", "v", "seed", "shape", "board")
                    )
    assert Counter(signatures.values()) == dict(cal=3, qual=3, test=4)
    for phase in ["prepare"] if prepared else ["prepare", "test"]:
        for w in range(3):
            rows = json.loads((src / f"{phase}-{w}.json").read_text())
            for row in rows:
                r, role, i = row["root"], row["role"], row["i"]
                assert (phase == "test") == (role == "test")
                it = ids[r][role][i]
                assert it["world"] == w and i not in parts[r, role]
                runs = row["runs"]
                assert (
                    set(runs) == set("ABCP")
                    and len({x["frame"] for x in runs.values()}) == 1
                )
                for k, v in runs.items():
                    audit(it, k, v)
                    if role == "test":
                        assert row["truth"] in ([0, 0], [0, 1], [1, 1])
                        if v["y"] is not None:
                            assert v["y"] == row["truth"][int(k != "A")]
                parts[r, role][i] = (it, runs, row["truth"])
    for r in ROOTS:
        for role in ["qual", "cal"] if prepared else ["qual", "cal", "test"]:
            n = len(ids[r][role])
            assert sorted(parts[r, role]) == list(range(n))
            parts[r, role] = [parts[r, role][i] for i in range(n)]
    return parts


def state(name, a, wall):
    return {"pool": 0, "front": int(wall), "history": int(a is not None)}[name]


def fit(cal, name):
    # No outcome labels used except valid intervention versus failure.
    bins = defaultdict(list)
    for item, runs, _ in cal:
        _, _, near, trees, _ = public(item)
        z = state(name, runs["A"]["y"], near in trees)
        for k in "BC":
            v = runs[k]
            if v["reason"] != "unavailable":
                bins[k, z].append((v["y"] is not None, len(v["actions"])))
    result = {}
    for k in "BC":
        for z in range(2):
            seq = bins[k, z]
            result[k, z] = (
                (sum(ok for ok, _ in seq) + 1) / (len(seq) + 2),
                mean(n for _, n in seq) if seq else 9,
            )
    return result


def posterior(a, b):
    if a == 1 or b == 0:
        return 0
    if a == 0 and b == 1:
        return 1
    return 1 / 3 if a is None and b is None else 0.5


def choose(name, a, wall, public_steps, rates, lam, eligible):
    if a == 1 or name == "A":
        return None
    if name in LEARN:
        z = state(name, a, wall)
        value = 0
        choice = None
        for k in "BC":
            if k not in eligible or (k == "C" and not public_steps["C"]):
                continue
            p, cost = rates[k, z]
            gain = (0.25 if a == 0 else 1 / 18) * p - lam * (
                public_steps["C"] if k == "C" else cost
            )
            if gain > value + 1e-12:
                choice, value = k, gain
        return choice
    k = name
    if name == "stop":
        k = None if a is None else "B"
    if name == "switch":
        k = "C" if a is None else "B"
    if k in ("C", "P") and not public_steps[k]:
        return None
    return k if k in eligible else None


def cost(rows, arms):
    return sum(len(runs[k]["actions"]) for _, runs, _ in rows for k in arms)


def analyze(src):
    data = load(src)
    stats = defaultdict(Counter)
    rates_by_root = {}
    records = defaultdict(dict)
    log = defaultdict(list)
    errors = defaultdict(list)
    ledger = Counter()
    for r in ROOTS:
        cal, qual, test = [data[r, k] for k in ("cal", "qual", "test")]
        for role, rows in [("cal", cal), ("qual", qual), ("test", test)]:
            ledger[role] += cost(rows, "ABCP")
        ledger["truth"] += 2 * len(test)
        passed = {
            k
            for k in "ABCP"
            if sum(runs[k]["y"] is not None for _, runs, _ in qual) >= 18
        }
        assert "A" in passed
        rates = {name: fit(cal, name) for name in LEARN}
        rates_by_root[r] = {
            n: {f"{k}-{z}": v for (k, z), v in rr.items()} for n, rr in rates.items()
        }
        for k in "ABCP":
            stats["qual"][k] += sum(runs[k]["y"] is not None for _, runs, _ in qual)
            stats["eligible"][k] += int(k in passed)
        costs = {}
        for name, arms in SETS.items():
            costs[name] = (cost(qual, arms), cost(cal, arms) if name in LEARN else 0)
        results = defaultdict(Counter)
        for i, (item, runs, truth) in enumerate(test):
            _, _, near, trees, _ = public(item)
            wall = near in trees
            lengths = {k: solve(item, k) for k in "CP"}
            a = runs["A"]["y"]
            obs = {0: "negative", 1: "positive", None: "miss"}[a]
            assert int(wall) == (item["z"] & 1)
            assert test[i - i % 4][2] == truth
            tags = [f"cell{item['z']}", obs, f"{obs}-side{item['z']//2}"]
            for tag in tags:
                stats[tag]["n"] += 1
                for k, v in runs.items():
                    stats[tag][k] += int(v["y"] is not None)
                    stats[tag][k + "-available"] += int(bool(v["actions"]))
            for name in LEARN:
                z = state(name, a, wall)
                errors[name].append(
                    (float(runs["B"]["y"] is not None) - rates[name]["B", z][0]) ** 2
                )
            for lam in PRICES:
                for name in SETS:
                    key = f"{name}/{lam}"
                    s = results[key]
                    picked = choose(
                        name, a, wall, lengths, rates.get(name), lam, passed
                    )
                    b = None
                    s["actions"] += len(runs["A"]["actions"])
                    if picked:
                        run = runs[picked]
                        s["actions"] += len(run["actions"])
                        b = run["y"]
                        s[picked] += 1
                        s["failed"] += int(b is None)
                    else:
                        s["stopped"] += 1
                    p = posterior(a, b)
                    s["sq"] += (p - int(truth[1] > truth[0])) ** 2
                    if lam == 0.005:
                        log[name].append((r, i, obs, picked, b, p))
        for key, s in results.items():
            name, lam = key.split("/")
            q, c = costs[name]
            steps = s["actions"] + 2 * len(test)
            total = steps + q + c
            brier = s["sq"] / len(test)
            records[key][r] = dict(
                s,
                qualification=q,
                calibration=c,
                stream=steps,
                total=total,
                brier=brier,
                operating=brier + float(lam) * steps / len(test),
                gross=brier + float(lam) * total / len(test),
            )
    summary = {}
    for key, runs in records.items():
        summary[key] = {
            k: mean(x.get(k, 0) for x in runs.values())
            for k in set().union(*runs.values())
        }
    return (
        dict(
            stats=stats,
            ledger=ledger,
            calibration=rates_by_root,
            brier_B={k: mean(v) for k, v in errors.items()},
            roots=records,
            summary=summary,
        ),
        log,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    metrics, trace = analyze(Path(sys.argv[1]))
    if len(sys.argv) > 2:
        with Path(sys.argv[2]).open("x") as f:
            json.dump(trace, f, sort_keys=True)
    print(json.dumps(metrics, sort_keys=True, indent=2))
