"""Finite-horizon decisions and independent trajectory audits. No Mars import."""

from collections import Counter
from functools import lru_cache
from statistics import mean
from pathlib import Path
import json
import sys

ROOTS = range(3211, 3219)
HORIZONS = (1, 8, 16, 32, 64)
PRICES = (0.0025, 0.005, 0.01)
METHODS = (
    "stop",
    "A",
    "B",
    "pair",
    "screen",
    "myopic",
    "plan",
    "warm",
    "public",
    "direct",
)
DIRECTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))
UNTRIED = -2
FAILED = -1
EMPTY = (UNTRIED, UNTRIED)


def move(p, a):
    return tuple(v + d for v, d in zip(p, DIRECTIONS[a]))


def audit(board, arm, run):
    p, f = (0, 0), 3
    actions = run["actions"]
    tool = False
    assert 1 <= len(actions) <= 9 and len(actions) == len(run["inventory"])
    reason = "timeout"
    for i, (a, (wood, pick, y)) in enumerate(zip(actions, run["inventory"])):
        assert a in range(6)
        if a < 4:
            p, f = move(p, a), a
            assert list(p) not in board and max(map(abs, p)) <= 3
        elif a == 4:
            if (
                not arm
                or tool
                or not pick
                or not all(
                    max(abs(a - b) for a, b in zip(p, obj)) <= 1 for obj in board[1:]
                )
            ):
                reason = "invalid_craft"
            else:
                tool = True
        elif list(move(p, f)) != board[0]:
            reason = "miss"
        elif tool != bool(arm):
            reason = "wrong_condition"
        else:
            reason = "valid"
        if reason != "timeout":
            assert i == len(actions) - 1
        if reason in ("valid", "timeout"):
            assert (wood, pick) == (1 - int(tool), int(tool))
    assert reason == run["reason"] and (reason != "timeout" or len(actions) == 9)
    assert run["y"] == (y if reason == "valid" else None)
    return len(actions)


def qualify(data, boards):
    rows = {}
    for row in data:
        assert row["updates"] == 160 and row["adam"]["lr"] == 0.03
        r, k = row["root"], row["arm"]
        counts = {}
        for phase, n in [("support", 48), ("qualification", 24)]:
            assert len(row[phase]) == len(boards[phase]) == n
            counts[phase] = sum(
                audit(b, k, run) for b, run in zip(boards[phase], row[phase])
            )
        assert all(t["reason"] == "valid" for t in row["support"])
        hits = sum(t["reason"] == "valid" for t in row["qualification"])
        assert hits == row["hits"] and (hits >= 18) == row["passed"]
        rows[r, k] = dict(counts, hits=hits, passed=hits >= 18)
    assert len(rows) == len(data) == 16 and set(rows) == {
        (r, k) for r in ROOTS for k in (0, 1)
    }
    return rows


def posterior(table, state):
    compatible = [t for t in table if all(v < 0 or v == x for v, x in zip(state, t))]
    if not compatible:
        raise ValueError("unobserved response profile")
    return compatible, mean(int(t[1] > t[0]) for t in compatible)


def observe(state, k, outcome):
    assert state[k] == UNTRIED
    value = FAILED if outcome is None else outcome
    return (value, state[1]) if k == 0 else (state[0], value)


def policy(table, price, setup, pass_rate, contact, steps):
    """At a decision node only observe remaining horizon, competence and local evidence."""

    @lru_cache(None)
    def distribution(state):
        rows, p = posterior(table, state)
        return (
            p * (1 - p),
            tuple(Counter(t[k] for t in rows) for k in (0, 1)),
            len(rows),
        )

    @lru_cache(None)
    def solve(n, ready, state):
        if n == 0:
            return 0, None
        risk, outcomes, total = distribution(state)
        best = risk + solve(n - 1, ready, EMPTY)[0]
        action = None
        if risk == 0:
            return best, action
        for k in (0, 1):
            if state[k] != UNTRIED or (k and ready < 0):
                continue
            training = k == 1 and ready == 0
            new = 1 if training else ready
            cost = price * steps[k]
            if contact[k] < 1:
                cost += (1 - contact[k]) * solve(n, new, observe(state, k, None))[0]
            for y, count in outcomes[k].items():
                cost += (
                    contact[k] * count / total * solve(n, new, observe(state, k, y))[0]
                )
            if training:
                cost = price * setup + pass_rate * cost
                if pass_rate < 1:
                    cost += (1 - pass_rate) * solve(n, -1, state)[0]
            if cost < best - 1e-10:
                best, action = cost, k
        return best, action

    return solve


def estimate(q, r):
    # Qualification geometry has public shortest paths of 3 / 6, deployment 2 / 7.
    # Add the observed overhead of qualification. No target stream trajectories used.
    other = [
        [v for (root, k), v in q.items() if root != r and k == arm] for arm in (0, 1)
    ]
    setup = mean(v["support"] + v["qualification"] for v in other[1])
    rate = mean(v["passed"] for v in other[1])
    passed = [[v for v in group if v["passed"]] for group in other]
    contact = tuple(mean(v["hits"] / 24 for v in g) if g else 0 for g in passed)
    steps = tuple(
        max(1, mean(v["qualification"] / 24 for v in g) + adjust) if g else 9
        for g, adjust in zip(passed, (-1, 1))
    )
    return setup, rate, contact, steps


def choose(name, solve, n, ready, state, p):
    a, b = state
    if name == "stop":
        return None
    if name in ("A", "B", "pair", "screen"):
        if name != "B" and a == UNTRIED:
            return 0
        if (
            name != "A"
            and b == UNTRIED
            and ready >= 0
            and (name != "screen" or 0 < p < 1)
        ):
            return 1
        return None
    return solve(1 if name == "myopic" else n, ready, state)[1]


def replay(name, cases, table, q, solve, price):
    root = cases[0]["root"]
    ready = int(name in ("warm", "public", "direct"))
    if ready and name == "warm" and not q[root, 1]["passed"]:
        ready = -1
    costs = Counter(score=2 * len(cases))
    trace = []
    for i, case in enumerate(cases):
        state = EMPTY
        choices = []
        for _ in range(4):
            _, p = posterior(table, state)
            k = choose(name, solve, len(cases) - i, ready, state, p)
            if k is None:
                break
            if k == 1 and ready == 0:
                for phase in ("support", "qualification"):
                    costs[phase] += q[root, 1][phase]
                costs["updates"] += 160
                ready = 1 if q[root, 1]["passed"] else -1
                choices.append("train")
                if ready < 0:
                    continue
            if k == 0 and not q[root, 0]["passed"] and name not in ("public", "direct"):
                state = observe(state, 0, None)
                continue
            tag = "AB"[k]
            choices.append(tag)
            costs[tag] += 1
            if name == "direct":
                # Separate contact records, never use the evaluation label as an input.
                outcome = case["control"][k]
                costs["actions"] += 1
            else:
                run = case["runs"][("rule" if name == "public" else "") + tag]
                outcome = run["y"]
                costs["actions"] += len(run["actions"])
            state = observe(state, k, outcome)
        else:
            raise RuntimeError("nonterminating decision")
        _, p = posterior(table, state)
        a, b = case["truth"]
        loss = (p - int(b > a)) ** 2
        trace.append(dict(actions=choices, state=state, p=p, loss=loss))
    steps = sum(costs[k] for k in ("support", "qualification", "actions", "score"))
    brier = mean(x["loss"] for x in trace)
    stats = {
        k: costs[k]
        for k in ("A", "B", "support", "qualification", "actions", "score", "updates")
    }
    return (
        dict(
            stats,
            root=root,
            brier=brier,
            steps=steps,
            objective=brier + price * steps / len(cases),
        ),
        trace,
    )


def analyze(path):
    read = lambda key: json.loads((path / (key + ".json")).read_text())
    boards = read("layouts")
    q = qualify(read("train"), boards)
    table = read("calibration")
    assert len(table) == 24 and all(t in [[0, 0], [1, 1], [0, 1]] for t in table)
    cases = read("cases")
    assert len(cases) == 512
    assert read("ids") == [
        {k: c[k] for k in ("root", "index", "board", "seed", "world")} for c in cases
    ]
    counts = {tag: Counter() for tag in ("coldA", "coldB", "A", "B", "ruleA", "ruleB")}
    frames = {}
    for c in cases:
        assert c["control"] == c["truth"]
        assert set(c["runs"]) == set(counts)
        for key, row in c["runs"].items():
            k = int(key.endswith("B"))
            assert row["seed"] == c["seed"]
            assert frames.setdefault(c["board"], row["frame"]) == row["frame"]
            counts[key]["steps"] += audit(boards["stream"][c["board"]], k, row)
            counts[key][row["reason"]] += 1
            if row["y"] is not None:
                assert row["y"] == c["truth"][k]
    assert len(frames) == 24 and len(set(frames.values())) == 24
    groups = {}
    traces = {}
    for price in PRICES:
        for r in ROOTS:
            stream = [c for c in cases if c["root"] == r]
            assert [c["index"] for c in stream] == list(range(64))
            planner = policy(table, price, *estimate(q, r))
            rule = policy(table, price, 0, 1, (1, 1), (2, 7))
            direct = policy(table, price, 0, 1, (1, 1), (1, 1))
            for h in HORIZONS:
                for name in METHODS:
                    solve = {"direct": direct, "public": rule}.get(name, planner)
                    stats, trace = replay(name, stream[:h], table, q, solve, price)
                    key = f"{price}/{h}/{name}"
                    groups.setdefault(key, []).append(stats)
                    if price == 0.005:
                        traces[f"{r}/{h}/{name}"] = trace
    summary = {
        key: {k: mean(v[k] for v in rows) for k in rows[0] if k != "root"}
        for key, rows in groups.items()
    }
    training = sum(v["support"] + v["qualification"] for v in q.values())
    costs = dict(
        prepare=training,
        calibration=2 * len(table),
        branches=sum(v["steps"] for v in counts.values()),
        truth=2 * len(cases),
        control=2 * len(cases),
    )
    result = dict(
        costs=costs,
        profiles=Counter(str(c["truth"]) for c in cases),
        execution=counts,
        summary=summary,
        roots=groups,
    )
    return result, traces


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    result, traces = analyze(Path(sys.argv[1]))
    if len(sys.argv) == 3:
        with Path(sys.argv[2]).open("x") as stream:
            json.dump(traces, stream, sort_keys=True)
    print(json.dumps(result, sort_keys=True, indent=2))
