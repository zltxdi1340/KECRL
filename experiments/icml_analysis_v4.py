"""B4 fixed-N paired analysis. The only official input is a complete audited score seal."""
from collections import Counter
from math import isfinite
from statistics import mean

from experiments.icml_claims_v1 import B_ROOTS, DELTA, interval, matrix, passes, require
from experiments.crafter_knowledge_skill_bridge_v2_protocol import SLOTS, STRATA, QUALIFICATION

LIMITS = dict(C=6674, D=7250)


def validate_training(arm, data):
    costs, checks = data["channels"], data["checks"]
    cold = {name.removeprefix(QUALIFICATION+"/") for name in checks if name.startswith(QUALIFICATION+"/")}
    reuse, fallback = "reuse" in checks, "fallback" in checks
    extended = checks.get("reuse") == "passed"
    registered = {slot for slot in cold if checks[QUALIFICATION+"/"+slot] == "passed"}
    if checks.get("fallback") == "passed":
        registered.add("wood_refill")
    require(arm in LIMITS and cold <= set(SLOTS) and set(checks.values()) <= {"passed","unresolved","failed"}
            and len(cold)+reuse+fallback == len(checks)
            and reuse == (arm == "D" and "wood_open" in registered)
            and (not reuse or "wood_refill" not in cold)
            and (not fallback or (reuse and not extended)) and data["extended"] is extended
            and sorted(registered) == data["registered"], "frozen bank")
    require(set(data["support"]) == set(SLOTS) and type(data["updates"]) is int
            and data["updates"] == 48*(len(cold)+fallback) <= 288 and len(data["retention"]) == 2
            and all(type(n) is int and 0 <= n <= 8 for n in data["retention"]), "optimizer or retention")
    bounds = dict(support=72*12, retention=16*12)
    if cold:
        bounds["qualification"] = 576*len(cold)
    if reuse:
        bounds["reuse"] = 576
    if fallback:
        bounds["fallback"] = 576
    require(set(costs) == set(bounds) and all(type(n) is int and 0 <= n <= bounds[key] for key,n in costs.items())
            and type(data["steps"]) is int and sum(costs.values()) == data["steps"], "training charges")


def validate_unit(row, binding):
    arm, train, score = row["arm"], row["train"], row["score"]
    require(row["root"] == binding["root"] and row["snapshot"] == binding["snapshot"]
            and row["knowledge"] == binding["knowledge"] and row["probe"] == binding["charge_each"]
            and type(row["probe"]) is int and 0 < row["probe"] <= 1586, "unpaired knowledge")
    validate_training(arm, train)
    outcomes = score["outcomes"]
    require(len(outcomes) == 24 and all(t["scene_id"] == f"icml-b3/{row['root']}/composition/{i}"
            and t["layer"] == STRATA[i//12] and type(t["success"]) is bool for i,t in enumerate(outcomes)),
            "terminal roster")
    require(type(score["steps"]) is int and 0 <= score["steps"] <= 576 and type(score["calls"]) is int
            and score["calls"] >= 0 and (not score["calls"] or train["extended"])
            and all(type(row[k]) is float and 0 < row[k] <= 600 and isfinite(row[k])
                    for k in ("train_seconds", "score_seconds")), "execution metadata")
    channels = dict(train["channels"], probe=row["probe"], composition=score["steps"])
    require(sum(channels.values()) <= LIMITS[arm], "arm budget")
    return dict(wins=sum(t["success"] for t in outcomes), steps=sum(channels.values()),
                channels=channels, updates=train["updates"], checks=train["checks"],
                reuse_attempt=int("reuse" in train["checks"]), fallback=int("fallback" in train["checks"]),
                extended=int(train["extended"]), calls=score["calls"], retention=train["retention"],
                train_seconds=row["train_seconds"], score_seconds=row["score_seconds"])


def analyze(rows, bindings):
    by = matrix(rows, B_ROOTS, "CD")
    require([b["root"] for b in bindings] == list(B_ROOTS) and
            len({b["snapshot"] for b in bindings}) == len(B_ROOTS), "knowledge cohort")
    paired = {}
    for binding in bindings:
        root = binding["root"]
        require(by[root,"C"]["train"]["support"] == by[root,"D"]["train"]["support"], "unmatched support")
        paired[root] = {a: validate_unit(by[root,a], binding) for a in "CD"}
    # Integer differences before scaling prevent artificial variance for a constant gap.
    gaps = [(pair["D"]["wins"]-pair["C"]["wins"])/24 for pair in paired.values()]
    steps = [pair["C"]["steps"]-pair["D"]["steps"] for pair in paired.values()]
    success, saving = interval(gaps), interval(steps)
    ni = passes(success, -DELTA)
    totals = {}
    for arm in "CD":
        units = [pair[arm] for pair in paired.values()]
        totals[arm] = {k:sum(u[k] for u in units) for k in (
            "wins","steps","updates","reuse_attempt","fallback","extended","calls","train_seconds","score_seconds")}
        channel = Counter()
        for unit in units:
            channel.update(unit["channels"])
        totals[arm].update(channels=dict(channel), skill_steps=totals[arm]["steps"]-channel["probe"],
                           rate=mean(u["wins"] for u in units)/24,
                           retention=[sum(u["retention"][i] for u in units) for i in (0,1)])
    return dict(n=len(paired), arms=totals, noninferior=ni, success_D_C=success, delta=DELTA,
                steps_C_D=saving, total_steps_C_D=sum(steps),
                total_ci95=None if saving["ci95"] is None else [x*len(steps) for x in saving["ci95"]],
                updates_C_D=totals["C"]["updates"]-totals["D"]["updates"], step_test_open=ni,
                saves_steps=ni and passes(saving,0), unique_physical_steps=totals["C"]["steps"]+
                totals["D"]["steps"]-totals["C"]["channels"]["probe"], per_root=paired)
