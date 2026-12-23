"""Frozen 40-root ALFWorld interaction. Panel positions are repeated measures."""
from math import sqrt
from statistics import mean, stdev

ROOTS = tuple(range(2026122101, 2026122141))
ARMS = ("Static", "K-only", "S-only", "Full")
CRITICAL = 2.0226909200367604
MATERIAL = .125


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def interval(values):
    require(len(values) == 40, "paired roots")
    point = mean(values)
    width = CRITICAL * stdev(values) / sqrt(40)
    lo = point-width if width else None
    return dict(mean=point, ci95=[lo, point+width] if width else None, lower975=lo,
                synergy=lo is not None and lo > 0, at_least_one_in_eight=point >= MATERIAL)


def analyze(train, scores, panel):
    require(len(panel) == len(set(panel)) == 8 and
            [row["root"] for row in train] == [row["root"] for row in scores] == list(ROOTS)
            and len({row["initial"] for row in train}) == 40, "unpaired or repeated roots")
    rows = []
    for learned, score in zip(train, scores, strict=True):
        require(score["train"] == learned["snapshot"] and set(score["arms"]) == set(ARMS)
                and set(learned["arms"]) == set(ARMS), "wrong training snapshot")
        arms = {}
        for i, arm in enumerate(ARMS):
            state = learned["arms"][arm]
            trials = score["arms"][arm]
            require(state["s"] == i//2 and state["k"] == i%2 and state["target_updates"] == 0 and
                    state["ordinary_updates"] == 48 and state["source_updates"] == i//2 and
                    state["source_gradients"] == 2*(i//2) and 0 < state["steps"] <= 47520,
                    "intervention or budget")
            require([t["scene"] for t in trials] == panel and all(type(t["success"]) is bool and
                    type(t["steps"]) is int and 0 <= t["steps"] <= 60 for t in trials), "terminal coverage")
            cost = sum(t["steps"] for t in trials)
            wins = sum(t["success"] for t in trials)
            arms[arm] = dict(wins=wins, countertop=sum(t["success"] for t in trials[:4]),
                             toilet=sum(t["success"] for t in trials[4:]), terminal_steps=cost,
                             charged_steps=state["steps"]+cost, qualified=state["target_registered"],
                             registrations=state["registrations"], decisions=sum(t["calls"] for t in trials),
                             dispatched=sum(t["executed"] for t in trials))
        for left, right in (ARMS[:2], ARMS[2:]):
            require(dict(learned["arms"][left], k=1) == learned["arms"][right], "unmatched skill settings")
        static, k, s, full = (arms[arm]["wins"] for arm in ARMS)
        rows.append(dict(root=learned["root"], arms=arms, interaction=((full-k)-(s-static))/8))
    totals = {}
    for arm in ARMS:
        sums = {key:sum(row["arms"][arm][key] for row in rows) for key in rows[0]["arms"][arm]}
        totals[arm] = dict(sums, rate=sums["wins"]/320)
    charged = sum(t["charged_steps"] for t in totals.values())
    terminal = sum(t["terminal_steps"] for t in totals.values())
    physical = terminal + sum(t["physical"] for t in train)
    require(physical <= charged <= 7680000 and terminal == sum(t["physical"] for t in scores), "costs")
    return dict(n=40, episodes=1280, arms=totals, charged=charged, physical=physical, terminal=terminal,
                interaction=interval([row["interaction"] for row in rows]), per_root=rows)
