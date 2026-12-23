"""Replay policies only after choice. No dependency on Mars, Torch or simulator state."""

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

ITEMS = ("diamond", "coal", "iron", "sapling")
SKILLS = ITEMS[1:3]
METHODS = (
    "history",
    "coal",
    "iron",
    "reachable",
    "choice",
    "plan",
    "rule",
    "direct",
    "cold",
)
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def bit(delta, index):
    assert delta in ({}, {ITEMS[index]: 1})
    return int(bool(delta))


def fit(records):
    return [tuple(bit(x, i) for i, x in enumerate(row)) for row in records]


def predict(table, h, k=None, outcome=None):
    subset = [row for row in table if h is None or row[0] == h]
    if outcome is not None:
        subset = [row for row in subset if row[k + 1] == outcome]
    if not subset:
        raise ValueError("unsupported pattern")
    return mean(row[-1] for row in subset)


def gains(table, h):
    rows = [row for row in table if h is None or row[0] == h]
    p = predict(rows, None)
    return [
        mean((predict(rows, None, k, row[k + 1]) - p) ** 2 for row in rows)
        for k in range(2)
    ]


def choose(method, values, ready, rates):
    if method == "history":
        return None
    if method in SKILLS:
        return SKILLS.index(method)
    if method == "reachable":
        return max(range(2), key=lambda k: (k in ready, rates[k]))
    if method == "plan":
        return max(range(2), key=lambda k: (values[k] * rates[k], k in ready))
    return max(range(2), key=lambda k: (values[k], k in ready))


def audit(row, board, k):
    p = (0, 0)
    f = 3
    contact = False
    assert 1 <= len(row["actions"]) <= 9
    for i, a in enumerate(row["actions"]):
        assert a in range(5)
        if a == 4:
            assert i == len(row["actions"]) - 1
            assert [p[j] + DIRECTIONS[f][j] for j in range(2)] == list(board[k])
            contact = True
        else:
            f = a
            p = tuple(p[j] + DIRECTIONS[a][j] for j in range(2))
            assert max(map(abs, p)) <= 3 and list(p) not in board
    assert contact == row["valid"] and (contact or len(row["actions"]) == 9)
    return len(row["actions"])


def qualifications(train, layouts):
    data = {}
    for row in train:
        r, k = row["root"], row["skill"]
        assert row["updates"] == 160 and row["adam"]["lr"] == 0.02
        meta = {}
        for role, n in [("support", 64), ("qualification", 24)]:
            b = layouts[str(r)][role]
            assert len(b) == len(row[role]) == n
            meta[role] = sum(audit(x, layout, k) for x, layout in zip(row[role], b))
        assert all(s["valid"] for s in row["support"])
        meta["hits"] = sum(x["valid"] for x in row["qualification"])
        assert (meta["hits"] >= 18) == row["qualified"]
        data[r, k] = meta
    assert len(data) == len(train) == 8
    return data


def evaluate(rows, table, q, method, prior=None, masked=False):
    stats = Counter()
    by_root = defaultdict(list)
    for (root, world), stream in rows.items():
        ready = {prior} if prior is not None and q[root, prior]["hits"] >= 18 else set()
        # Predict the rate after training from other development roots. No test data.
        rates = [
            (
                q[root, k]["hits"] / 24
                if k in ready
                else mean(
                    v["hits"] / 24 if v["hits"] >= 18 else 0
                    for (r, j), v in q.items()
                    if r != root and j == k
                )
            )
            for k in range(2)
        ]
        attempted = set()
        for case in stream:
            h = None if masked else bit(case["history"], 0)
            stats["history_steps"] += int(not masked)
            k = choose(method, gains(table, h), ready, rates)
            y = None
            if k is not None:
                stats[f"pick_{k}"] += 1
                if (
                    method not in ("rule", "cold", "direct")
                    and k not in ready
                    and k not in attempted
                ):
                    attempted.add(k)
                    for role in ("support", "qualification"):
                        stats[role] += q[root, k][role]
                    stats["updates"] += 160
                    stats[f"practice_{k}"] += 1
                    if q[root, k]["hits"] >= 18:
                        ready.add(k)
                if method == "direct":
                    y = bit(case["direct"][k], k + 1)
                    stats["probe"] += 1
                elif method in ("rule", "cold") or k in ready:
                    tag = method if method in ("rule", "cold") else "trained"
                    run = case["options"][SKILLS[k]][tag]
                    stats["probe"] += len(run["actions"])
                    if run["valid"]:
                        y = bit(run["delta"], k + 1)
            stats["valid"] += int(y is not None)
            p = predict(table, h, k, y)
            truth = bit(case["truth"], 3)
            by_root[root].append((p - truth) ** 2)
            stats["score"] += 1
    stats["steps"] = sum(
        stats[key]
        for key in ("history_steps", "support", "qualification", "probe", "score")
    )
    return dict(
        stats,
        brier=mean(map(mean, by_root.values())),
        roots={r: mean(x) for r, x in by_root.items()},
    )


def analyze(out):
    read = lambda fn: json.loads((out / (fn + ".json")).read_text())
    layouts = read("layouts")
    q = qualifications(read("train"), layouts)
    table = fit(read("calibration"))
    cases = read("evaluation")
    streams = defaultdict(list)
    frames = defaultdict(set)
    controllers = defaultdict(Counter)
    for c in cases:
        r, i = c["root"], c["index"]
        streams[r, c["world"]].append(c)
        for k, name in enumerate(SKILLS):
            for tag, run in c["options"][name].items():
                frames[r, i].add(run["frame"])
                steps = audit(run, layouts[str(r)]["evaluation"][i], k)
                if run["valid"]:
                    assert run["delta"] == c["direct"][k]
                counts = controllers[tag]
                counts["steps"] += steps
                counts["hits"] += int(run["valid"])
                counts["total"] += 1
                counts[f"hits_{k}"] += int(run["valid"])
                counts[f"root_{r}"] += int(run["valid"])
                counts["positive"] += int(run["valid"] and bool(run["delta"]))
    assert len(frames) == 96 and all(len(v) == 1 for v in frames.values())
    assert len(streams) == 16 and all(
        sorted(c["index"] for c in s) == list(range(24)) for s in streams.values()
    )
    costs = dict(
        train=sum(d["support"] + d["qualification"] for d in q.values()),
        episodes=sum(c["steps"] for c in controllers.values()),
        single_step=4 * len(cases),
        calibration=4 * len(table),
    )
    summary = dict(
        controllers=controllers,
        costs=costs,
        qualification={f"{r}-{k}": v for (r, k), v in q.items()},
        values=[gains(table, h) for h in (0, 1, None)],
        core={m: evaluate(streams, table, q, m) for m in METHODS},
        exchange={
            f"{p}-{mask}": evaluate(streams, table, q, "choice", p, mask)
            for p in (None, 0, 1)
            for mask in (True, False)
        },
    )
    extra = {}
    for name, group in read("extra").items():
        losses = []
        for raw in group:
            # Explicit zero increase in the designated inventory item, even if another dropped.
            h, a, b, t = (int(x.get(item, 0) > 0) for x, item in zip(raw, ITEMS))
            k = choose("choice", gains(table, h), set(), [1, 1])
            losses.append((predict(table, h, k, (a, b)[k]) - t) ** 2)
        extra[name] = dict(example=group[0], brier=mean(losses))
    summary["extra"] = extra
    return summary


if __name__ == "__main__":
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
