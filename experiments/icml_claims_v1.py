"""Candidate estimands and receipt replay only. No execution or release path."""
from collections import Counter
from math import sqrt
from re import fullmatch
from statistics import mean, stdev

from experiments.crafter_knowledge_skill_bridge_v2_execution import verdict
from experiments.crafter_knowledge_skill_bridge_v2_protocol import SLOTS, require

A_ARMS = ("Static", "K-only", "S-only", "Full")
DELTA = 1 / 24
# scipy.stats.t.ppf(.975, n-1), pinned for the separate CPU environment.
CRITICAL = {40: 2.0226909200367604, 48: 2.0117405137297655}
A_ROOTS = tuple(range(2026122101, 2026122141))
B_ROOTS = tuple(range(2026122201, 2026122249))


def interval(values):
    n = len(values)
    estimate = mean(values)
    half = CRITICAL[n] * stdev(values) / sqrt(n)
    bounds = [estimate - half, estimate + half] if half else None
    return dict(mean=estimate, ci95=bounds, lower975=bounds[0] if bounds else None)


def passes(result, threshold):
    return result["lower975"] is not None and result["lower975"] > threshold


def matrix(rows, roots, arms):
    by = {(row["root"], row["arm"]): row for row in rows}
    require(all(type(row["root"]) is int for row in rows) and len(rows) == len(by)
            and set(by) == {(r, a) for r in roots for a in arms},
            "missing, duplicate or unexpected root/arm")
    return by


def rate(row, roster):
    results = row["terminal"]
    require([x["scene_id"] for x in results] == list(roster)
            and all(type(x["success"]) is bool for x in results), "terminal roster or outcome")
    return mean(int(x["success"]) for x in results)


def interaction(rows, panel):
    """A fixed unseen panel is shared across independent stream draws."""
    require(len(panel) == len(set(panel)) == 8 and all(type(x) is str and x for x in panel), "panel")
    by = matrix(rows, A_ROOTS, A_ARMS)
    rates = {a: [rate(by[r, a], panel) for r in A_ROOTS] for a in A_ARMS}
    values = [f - k - s + b for b, k, s, f in zip(*rates.values(), strict=True)]
    result = interval(values)
    return dict(rates={a: mean(v) for a, v in rates.items()}, per_root=values,
                interaction=result, synergy=passes(result, 0))


def check_roles(groups, excluded=()):
    seen = set(excluded)
    for role, items in groups.items():
        require(items and len(set(items)) == len(items) and not seen.intersection(items),
                f"duplicate, empty or historical role: {role}")
        seen.update(items)


def b_roster(root):
    """Logical positions only. Physical layout/RGB bindings are a separate prerequisite."""
    def ids(name, count):
        return [f"{root}/{name}/{i}" for i in range(count)]

    return {**{f"support/{s}": ids(f"support/{s}", 12) for s in SLOTS},
            **{f"qualify/{s}": ids(f"qualify/{s}", 48) for s in SLOTS},
            "fallback": ids("fallback", 48), "retention": ids("retention", 8),
            "terminal": ids("wood_threshold_witness", 12) + ids("cross_material", 12)}


def bounded_count(value, cap):
    require(type(value) is int and 0 <= value <= cap, "invalid step count")
    return value


def replay(row):
    """Replay audited development/synthetic trials. Each actual step is charged once."""
    require(type(row["root"]) is int and row["root"] in B_ROOTS, "candidate root")
    plan = b_roster(row["root"])
    check_roles(plan)
    blocks = row["blocks"]
    weights = row["weights"]
    require(all(isinstance(d, str) and fullmatch("[0-9a-f]{64}", d)
                for d in (row["knowledge"], row["support_digest"], *weights.values())),
            "missing knowledge, support or Policy digest")
    used = set()
    costs = Counter(probe=bounded_count(row["probe"], 1200))
    require(row["probe"] > 0 and row["arm"] in ("C", "D") and type(row["wall_ms"]) is int and row["wall_ms"] > 0,
            "arm or wall clock")

    def charge(name, role, channel, cap=12):
        require(name in blocks and name not in used, "missing or repeated phase")
        used.add(name)
        trials = blocks[name]
        require([t["scene_id"] for t in trials] == plan[role], "phase identity mismatch")
        costs[channel] += sum(bounded_count(t["steps"], cap) for t in trials)
        return trials

    def qualify(name, role, channel):
        trials = charge(name, role, channel)
        slot = "wood_open" if name == "reuse" else "wood_refill" if name == "fallback" else name.split("/")[1]
        require(slot in weights and all(t["before"] == t["after"] == weights[slot] for t in trials),
                "frozen Policy changed or wrong source")
        require(all(type(t["preset_heading"]) is int and t["preset_heading"] == i % 4
                    and type(t["handoff_observed"]) is bool for i, t in enumerate(trials)),
                "heading/handoff provenance")
        return verdict(trials)["status"] == "passed"

    registered = set()
    extended = fallback = False
    trained = []
    for slot in SLOTS:
        support = "support/" + slot
        samples = charge(support, support, "sampling")
        require(all(type(t["usable"]) is bool for t in samples), "support status")
        q = "qualify/" + slot
        if slot == "wood_refill" and row["arm"] == "D" and "wood_open" in registered:
            extended = qualify("reuse", q, "reuse")
            if extended:
                continue
            fallback = True
            q = "fallback"
        if any(t["usable"] for t in samples):
            trained.append(slot)
            if qualify(q, q, "fallback" if q == "fallback" else "qualification"):
                registered.add(slot)
    for name in ("before", "after"):
        charge(name, "retention", "retention")
    require(set(weights) == set(trained) and used == set(blocks) and trained == row["trained"]
            and sorted(registered) == row["registered"]
            and type(row["updates"]) is int and row["updates"] == 48 * len(trained)
            and row["extended"] is extended, "unexpected cost, optimizer or registration path")
    success = rate(row, plan["terminal"])
    calls = 0
    for t in row["terminal"]:
        require(t["reuse_weight"] is None or (extended and t["reuse_weight"] == weights["wood_open"]),
                "unverified cross-SPI call")
        calls += int(t["reuse_weight"] is not None)
    costs["terminal"] = sum(bounded_count(t["steps"], 24) for t in row["terminal"])
    cap = 1200 + (5664 if row["arm"] == "D" else 5088)
    require(sum(costs.values()) == bounded_count(row["physical"], cap),
            "physical ledger mismatch")
    return dict(rate=success, costs=dict(costs), steps=sum(costs.values()), updates=row["updates"],
                wall_ms=row["wall_ms"], fallback_attempt=fallback, extended=extended, reuse_calls=calls)


def reuse(rows):
    by = matrix(rows, B_ROOTS, "CD")
    units = {key: replay(row) for key, row in by.items()}
    for root in B_ROOTS:
        c, d = by[root, "C"], by[root, "D"]
        require(all(c[k] == d[k] for k in ("probe", "knowledge", "support_digest"))
                and all(c["blocks"][f"support/{s}"] == d["blocks"][f"support/{s}"] for s in SLOTS),
                "unpaired knowledge cost or support")
    success = interval([units[r, "D"]["rate"] - units[r, "C"]["rate"] for r in B_ROOTS])
    steps = [units[r, "C"]["steps"] - units[r, "D"]["steps"] for r in B_ROOTS]
    saving = interval(steps)
    ni = passes(success, -DELTA)
    totals = {}
    for arm in "CD":
        arm_units = [units[r, arm] for r in B_ROOTS]
        totals[arm] = dict(rate=mean(u["rate"] for u in arm_units),
                           **{k: sum(u[k] for u in arm_units)
                              for k in ("steps", "updates", "wall_ms", "fallback_attempt", "extended", "reuse_calls")})
    return dict(arms=totals, success_D_C=success, noninferior=ni, steps_C_D=saving,
                updates_C_D=totals["C"]["updates"] - totals["D"]["updates"],
                total_steps_C_D=sum(steps), total_ci95=[len(steps)*v for v in saving["ci95"]]
                if saving["ci95"] else None, saves_steps=ni and passes(saving, 0),
                per_root={r: {a: units[r, a] for a in "CD"} for r in B_ROOTS})
