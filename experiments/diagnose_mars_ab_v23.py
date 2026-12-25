"""Supplemental checks, strictly after paired replay, no interaction or tuning."""

from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from statistics import mean
import sys
from experiments.audit_mars_ab_v23 import traces, panels, load, publish, GROUPS
from src.algorithms.mars_ab_v23 import Open
from experiments.mars_ab_v23 import LIMIT


def action(d):
    return d["kind"], tuple(d["actions"]), d.get("family"), d.get("tile")


def masking(ds, budget):
    agent = Open(ds[0]["seeds"][1], "kecrl")
    c = Counter()
    for doc in ds:
        agent.reset(doc["j"])
        agent.rng.seed(doc["seeds"][2])
        o = doc["initial"]
        t = 0
        for r in doc["records"]:
            left = min(LIMIT - t, budget - agent.steps)
            if c["n"] % 16 == 0:
                clone = deepcopy(agent)
                clone.evidence.count.clear()
                clone.evidence.hits.clear()
                alt = clone.choose(o, left)
                c["sample"] += 1
                c["different"] += action(alt) != action(r["d"])
                c["flip"] += (alt["kind"] == "practice") != (
                    r["d"]["kind"] == "practice"
                )
            d = agent.choose(o, left)
            assert d == r["d"]
            assert agent.update(o, d, r["events"]) == r["result"]
            c["n"] += 1
            t += len(r["events"])
            o = r["events"][-1]["after"]
        assert agent.evidence.history == doc["evidence"]
        agent.evidence.history = []
    assert agent.steps == budget
    return dict(c)


def exact(ds, held, budget):
    # Integrate right-continuous post-step errors at steps 1...budget.
    answers = defaultdict(list)
    for p in held:
        answers[p["kind"], p["tile"], p["field"]].append(p["y"])
    losses = {k: 0.25 for k in answers}
    n = Counter()
    y = Counter()
    last = 1
    accum = 0.0
    for doc in ds:
        for t, a, b, f, v, _, _ in doc["evidence"]:
            key = a, b, f
            if key not in answers:
                continue
            assert last <= t <= budget
            accum += (t - last) * mean(losses.values())
            last = t
            n[key] += 1
            y[key] += v
            pred = (1 + y[key]) / (2 + n[key])
            losses[key] = mean((pred - z) ** 2 for z in answers[key])
    accum += (budget - last + 1) * mean(losses.values())
    return dict(
        exact_auc=accum / budget,
        **{k: mean(v for t, v in losses.items() if t[0] == k) for k in ("move", "do")},
    )


def retention(ds, group, budget):
    early = set()
    late = set()
    used = set()
    for doc in ds:
        t = doc.get("offset", 0)
        for r in doc["records"]:
            t += len(r["events"])
            d = r["d"]
            if d["mode" if group == "A" else "kind"] != "reuse":
                continue
            if group == "A":
                key = doc["channels"][d["k"]]
                if key not in ("food", "drink", "energy"):
                    continue
                ok = r["result"]["ok"]
                clock = doc["j"] + 1
            else:
                key = d["family"] + "/" + d["tile"]
                ok = r["result"]["success"]
                clock = t
            if clock <= budget / 4 and ok:
                early.add(key)
            if clock > budget * 3 / 4:
                used.add(key)
                if ok:
                    late.add(key)
    return dict(
        early=len(early),
        retained=len(early & late),
        not_called=len(early - used),
        unsuccessful=len((early & used) - late),
    )


def diagnose(root, stage, i):
    stat = load(root / stage / f"audit-{i}.json")
    out = {}
    for g in ("A", "B"):
        out[g] = {}
        held = panels(root, stage, i, g)
        for arm, row in stat[g].items():
            ds = list(traces(root, stage, i, g, arm))
            budget = GROUPS[stage][1 if g == "A" else 2]
            d = retention(ds, g, budget)
            assert row["kept"] == d["retained"] and row["early"] == d["early"]
            if g == "B":
                d.update(exact(ds, held, budget))
                assert abs((d["move"] + d["do"]) * 0.5 - row["curve"][-1]) < 1e-10
                if arm == "kecrl":
                    d.update(masking(ds, budget))
            out[g][arm] = d
    return out


if __name__ == "__main__":
    root, stage, i = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    publish(root / stage / f"diagnostic-{i}.json", diagnose(root, stage, i))
