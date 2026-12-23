"""Read-only, independent ledger and stop-policy replay, without simulator imports."""

from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json
import sys

GROUPS = ("opposite", "right", "oblique")
BRANCHES = ("A", "old", "local", "full", "switch", "back", "shortest")
ARMS = BRANCHES + ("auto", "legacy_diagnostic", "feedback_diagnostic", "evidence_back")
HORIZONS = (8, 32, 128)
PRICES = (0.0025, 0.005, 0.01)
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def audit(item, row, b):
    sand, t, f = item["board"]
    a = row["actions"]
    assert 1 <= len(a) <= 9 and len(a) == len(row["stocks"])
    p = [0, 0]
    facing = 3
    home = False
    tool = False
    valid = False
    for i, (action, (wood, pick, y)) in enumerate(zip(a, row["stocks"])):
        assert action in range(6)
        if tool and p == [0, 0]:
            home = True
        if action < 4:
            p = [u + v for u, v in zip(p, DIRS[action])]
            assert max(map(abs, p)) <= 4 and p not in item["board"]
            facing = action
        elif action == 4:
            at_both = all(
                max(abs(u - v) for u, v in zip(p, obj)) <= 1 for obj in (t, f)
            )
            if not at_both or not pick or tool or b == "A":
                assert i == len(a) - 1
            else:
                tool = True
        else:
            assert i == len(a) - 1
            valid = [u + v for u, v in zip(p, DIRS[facing])] == sand and tool == (
                b != "A"
            )
        if action != 4 or (tool and a[: i + 1].count(4) == 1):
            if action != 5 or valid:
                assert (wood, pick) == (1 - int(tool), int(tool))
    aim = [u + v for u, v in zip(p, DIRS[facing])]
    assert len(a) == 9 or a[-1] in (4, 5)
    if valid:
        stage = "valid"
    elif b == "A":
        stage = "sample"
    elif not pick:
        stage = "pre"
    elif home or aim == sand:
        stage = "sample"
    else:
        stage = "return"
    assert row["stage"] == stage and row["y"] == (y if valid else None)
    return len(a)


def valid(rows):
    return sum(r["stage"] == "valid" for r in rows)


def price(rows):
    return sum(len(r["actions"]) for r in rows)


def stats(items, rows):
    groups = {}
    for g in GROUPS:
        selected = [v for i, v in zip(items, rows) if i["group"] == g]
        assert len(selected) == 6
        groups[g] = ((valid(selected) + 1) / 8, price(selected) / 6)
    return groups


def repair(pilot, prior, h, lam, support):
    # Ignore unknown future outcomes. Compare the best plausible gain with the setup budget.
    current = mean(max(0, p * 0.25 - lam * c) for p, c in prior.values())
    upper = max(0, 0.25 - 5 * lam)
    if h * 2 / 3 * (upper - current) <= lam * (support + 18 * 9):
        return "old"
    failures = [x["stage"] for x in pilot if x["stage"] != "valid"]
    if not failures:
        return "old"
    return "local" if failures.count("return") > len(failures) / 2 else "full"


def forecast(a, b):
    if a == 1 or b == 0:
        return 0
    if a == 0 and b == 1:
        return 1
    if a == 0 or b == 1:
        return 0.5
    return 1 / 3


def decide(a, p, c, lam):
    gain = {0: 0.25, 1: 0, None: 1 / 18}[a]
    return gain * p > lam * c


def replay(method, rows, ids, training, h, lam):
    q = training["qual"]
    pilot = training["probe"]
    prior = stats(ids["probe"], pilot)
    costs = Counter(score=2 * h, Aqual=price(q["A"]))
    branch = method
    gated = not method.endswith("_diagnostic")
    if method == "auto":
        branch = repair(pilot, prior, h, lam, price(training["support"]))
    if method in ("old", "auto", "feedback_diagnostic"):
        costs["probe"] = price(pilot)
    if method in ("legacy_diagnostic", "feedback_diagnostic"):
        branch = "old"
    if method == "evidence_back":
        branch = "back"
    requested = branch
    if branch in ("local", "full"):
        costs["support"] = price(training["support"])
    if branch != "A" and gated:
        costs["Bqual"] = price(q[branch])
        if valid(q[branch]) < 14:
            if method == "auto" and branch != "old":
                costs["Bqual"] += price(q["old"])
                branch = "old" if valid(q["old"]) >= 14 else "A"
            else:
                branch = "A"
    if branch == "old":
        rates = prior
    else:
        rates = stats(ids["qual"], q[branch])
    losses = []
    actions = Counter()
    for item, episode in zip(ids["test"][:h], rows[:h]):
        a = None
        if valid(q["A"]) >= 14:
            run = episode["runs"]["A"]
            costs["Asteps"] += len(run["actions"])
            a = run["y"]
        b = None
        if a == 1:
            actions["resolved"] += 1
        elif branch == "A":
            actions["unavailable"] += 1
        elif method not in ("legacy_diagnostic", "evidence_back") and not decide(
            a, *rates[item["group"]], lam
        ):
            actions["cost_stop"] += 1
        else:
            actual = episode["runs"][branch]
            costs["Bsteps"] += len(actual["actions"])
            b = actual["y"]
            actions["attempt"] += 1
            actions["failure"] += int(b is None)
        p = forecast(a, b)
        y = int(episode["truth"][1] > episode["truth"][0])
        losses.append((p - y) ** 2)
    steps = sum(costs.values())
    return dict(
        request=requested,
        deployed=branch,
        ledger=dict(costs),
        decisions=dict(actions),
        steps=steps,
        loss=mean(losses),
        total=mean(losses) + lam * steps / h,
        updates=64 if requested in ("local", "full") else 0,
    )


def read(path):
    return json.loads(path.read_text())


def precheck(src):
    ids = read(src / "ids.json")
    tr = read(src / "train.json")
    assert set(ids) == set(tr) == {str(r) for r in range(3211, 3219)}
    roles = {}
    seeds = set()
    for r, t in tr.items():
        for name, items in ids[r].items():
            for item in items:
                shape = tuple(item["shape"])
                assert roles.setdefault(shape, name) == name
                for k in range(3 if name == "test" else 1):
                    assert item["seed"] + k not in seeds
                    seeds.add(item["seed"] + k)
        for b, v in t["updates"].items():
            assert v["steps"] == 64 and v["adam"]["lr"] == 0.01
            n = sum(
                len(row["actions"]) if b == "full" else row["actions"].index(4)
                for row in t["support"]
            )
            assert v["examples"] == n
        assert set(t["qual"]) == set(BRANCHES)
        for role, b, runs in [
            ("probe", "old", t["probe"]),
            ("support", "teacher", t["support"]),
        ] + [("qual", k, v) for k, v in t["qual"].items()]:
            assert len(runs) == len(ids[r][role]) == (12 if role == "support" else 18)
            for item, row in zip(ids[r][role], runs):
                audit(item, row, b)
    assert Counter(roles.values()) == dict(probe=6, support=6, qual=6, test=10)
    return ids, tr


def analyze(src):
    ids, tr = precheck(src)
    data = {r: {} for r in ids}
    for w in range(3):
        for r, parts in read(src / f"world-{w}.json").items():
            for i, v in parts.items():
                assert ids[r]["test"][int(i)]["world"] == w and int(i) not in data[r]
                data[r][int(i)] = v
    controls = defaultdict(Counter)
    ledger = Counter()
    runs = {}
    calibration = defaultdict(list)
    bygroup = defaultdict(Counter)
    frames = {}
    for r, items in ids.items():
        assert sorted(data[r]) == list(range(128))
        stream = [data[r][j] for j in range(128)]
        t = tr[r]
        ledger["probe"] += price(t["probe"])
        ledger["support"] += price(t["support"])
        ledger["qualification"] += sum(price(a) for a in t["qual"].values())
        for k in BRANCHES:
            controls[k]["qualified"] += int(valid(t["qual"][k]) >= 14)
            controls[k]["q_hits"] += valid(t["qual"][k])
        priors = stats(items["probe"], t["probe"])
        pooled = (1 + valid(t["probe"])) / 20
        for case, item in zip(stream, items["test"]):
            assert case["truth"] in ([0, 0], [0, 1], [1, 1])
            assert set(case["runs"]) == set(BRANCHES)
            ledger["truth"] += 2
            g = item["group"]
            for b, row in case["runs"].items():
                assert (
                    frames.setdefault(str(item["board"]), row["frame"]) == row["frame"]
                )
                n = audit(item, row, b)
                ledger["branches"] += n
                if row["stage"] == "valid":
                    assert row["y"] == case["truth"][int(b != "A")]
                controls[b][row["stage"]] += 1
                controls[b]["steps"] += n
                controls[b]["craft"] += int(any(s[1] for s in row["stocks"]))
                bygroup[g][b] += int(row["stage"] == "valid")
            bygroup[g]["n"] += 1
            bygroup[g]["sum_p"] += priors[g][0]
            old = case["runs"]["old"]
            for b in ("local", "switch", "back"):
                seq = old["actions"]
                j = seq.index(4) + 1 if 4 in seq else len(seq)
                assert case["runs"][b]["actions"][:j] == seq[:j]
            hit = int(old["stage"] == "valid")
            for name, p in [
                ("legacy", 1),
                ("pooled", pooled),
                ("grouped", priors[g][0]),
            ]:
                v = (hit - p) ** 2
                calibration[name].append(v)
                if case["runs"]["A"]["y"] == 0:
                    calibration[name + "_need"].append(v)
        for h in HORIZONS:
            for lam in PRICES:
                for method in ARMS:
                    runs.setdefault(f"{h}/{lam}/{method}", {})[r] = replay(
                        method, stream, items, t, h, lam
                    )
    summary = {}
    for key, d in runs.items():
        v = list(d.values())
        summary[key] = {
            k: mean(row[k] for row in v) for k in ("steps", "loss", "total", "updates")
        }
        for name in ("request", "deployed"):
            summary[key][name] = Counter(row[name] for row in v)
        summary[key]["decisions"] = sum((Counter(x["decisions"]) for x in v), Counter())
    return dict(
        controls=controls,
        ledger=ledger,
        groups=bygroup,
        summary=summary,
        roots=runs,
        calibration={k: mean(v) for k, v in calibration.items()},
        frames=len(frames),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable receipt checks")
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2, sort_keys=True))
