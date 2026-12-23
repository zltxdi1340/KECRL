"""Read-only post-audit cross-check of B4. No native environment, training or phase entry."""
from collections import Counter
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np
from scipy import stats

BASE = Path("/data/zl202621/KECRL")
CONFIG = Path(__file__).resolve().parents[1]/"configs"
AREA = BASE/"results/icml-bridge-v4-20261219"
LOG = BASE/"logs/icml-stage5-20261219"
FROZEN = "ec62b9888fb5e24d30978731f83ceb9e44d0c5240e42af679f4272c97f49183f"
ROOTS = list(range(2026122201, 2026122249))
ORDER = [[r, arm] for i, r in enumerate(ROOTS) for arm in ("CD" if i % 2 == 0 else "DC")]
LAYERS = ("wood_threshold_witness", "cross_material")


def check(ok, why):
    if not ok:
        raise ValueError(why)


def pinned(path, stamp):
    check(path.resolve(strict=True) == path, "path drift")
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == stamp, "hash drift")
    return raw


def load(path, stamp):
    return json.loads(pinned(path, stamp))


def phase_seals(name, pin):
    folder = AREA/name
    audit = load(folder/"audit.json", pin)
    seal = load(folder/"seal.json", audit["seal"])
    grant = load(CONFIG/f"icml_bridge_v4_{name}_release.json", seal["release"])
    check(grant == dict(schema="icml-b4-grant", phase=name, freeze=FROZEN, prerequisite=seal["prerequisite"],
                        output=str(folder), authorized=True, terminal_access=name=="score", roots=ROOTS),
          "grant drift")
    for data in (audit, seal):
        check(data["freeze"] == FROZEN and data["phase"] == name and
              [row["key"] for row in data["rows"]] == ORDER, "incomplete audit")
    return seal, audit


def operations(events):
    counts = Counter()
    pending = None
    for line in events.splitlines():
        event = json.loads(line)
        if pending is None:
            check(event["event"] == "begin", "missing begin")
            pending = event
        else:
            check(event == dict(pending, event="finish"), "completion mismatch")
            counts[event["kind"]] += 1
            pending = None
    check(pending is None and counts["trial"] > 0, "truncated journal")
    return counts


def unit(name, ref, audit):
    root, arm = ref["key"]
    path = AREA/name/f"{root}-{arm}"
    data = load(path/"unit.json", ref["raw"])
    counts = operations(pinned(path/"events.jsonl", ref["journal"]))
    check(data["summary"] == audit["summary"] and data["seconds"] == audit["seconds"], "unit audit")
    check(counts["step"] == data["summary"]["steps"] and counts["update"] == data["summary"].get("updates", 0),
          "journal charge")
    return data, counts


def paired(values):
    x = np.asarray(values, dtype=float)
    check(x.shape == (48,) and np.isfinite(x).all(), "48 paired roots required")
    lower = bounds = None
    if x.min() != x.max():
        bounds = list(map(float, stats.t.interval(.95, 47, loc=x.mean(), scale=stats.sem(x))))
        lower = bounds[0]
    return dict(mean=float(x.mean()), ci95=bounds, lower975=lower)


def verify_interval(result, expected):
    for field in ("mean", "lower975", "ci95"):
        x, y = result[field], expected[field]
        check((x is y) if x is None or y is None else np.allclose(x, y, atol=1e-10, rtol=0), "CI mismatch")


def recount(train, score, probe, ntrain, nscore):
    stages = train["stages"]
    charges = Counter(probe=probe)
    counts = Counter()
    for key, rows in stages.items():
        label = {"development_support":"support", "independent_qualification":"qualification",
                 "before":"retention", "after":"retention", "reuse":"reuse", "fallback":"fallback"}[key.split("/")[0]]
        check(len(rows) == {"support":12, "retention":8}.get(label, 48), "batch size")
        charges[label] += sum(len(t["trace"]) for t in rows)
        counts[label] += len(rows)
    check(sum(counts.values()) == ntrain and counts["support"] == 72 and counts["retention"] == 16, "trial costs")
    retention = [sum(t["success"] for t in stages[x]) for x in ("before", "after")]
    checks = train["summary"]["checks"]
    check(all(q["pid"] != train["pid"] for q in train["qualifications"].values())
          and set(checks) == set(train["qualifications"]), "independent qualification")
    check(all(f["adam_lr"] == .018 and f["updates"] == 48 for f in train["fits"].values()), "Adam settings")
    trials = score["trials"]
    check(len(trials) == nscore == 24, "terminal count")
    counts["composition"] = len(trials)
    charges["composition"] = sum(len(t["trace"]) for t in trials)
    calls = sum(q["selected_spi"] == "wood_open" and q["slot"] == "wood_refill"
                for t in trials for q in t["requests"])
    return dict(wins=sum(t["success"] for t in trials), steps=sum(charges.values()), channels=dict(charges),
                updates=48*len(train["fits"]), calls=calls, reuse_attempt=int("reuse" in stages),
                extended=int(checks.get("reuse") == "passed"), fallback=int("fallback" in stages),
                retention=retention, checks=checks, train_seconds=train["seconds"], score_seconds=score["seconds"]), counts


def crosscheck(score_pin, report_pin):
    config = load(CONFIG/"icml_bridge_freeze_v4.json", FROZEN)
    score, scored = phase_seals("score", score_pin)
    train, trained = phase_seals("train", score["prerequisite"])
    check(train["prerequisite"] is None, "unexpected admission")
    report = load(LOG/"analysis.json", report_pin)
    check(report["freeze"] == FROZEN and report["train_audit"] == score["prerequisite"] and
          report["score_audit"] == score_pin and report["n"] == len(ROOTS) and report["delta"] == 1/24
          and report["pairs"] == config["protocol"]["pairs"], "analysis provenance")
    bindings = load(BASE/"logs/icml-v3-20261219/pairs.json", report["pairs"])["rows"]
    check([row["root"] for row in bindings] == ROOTS, "knowledge roots")
    charges = {r["root"]:r["charge_each"] for r in bindings}
    totals = {a:Counter() for a in "CD"}
    batches = {a:Counter() for a in "CD"}
    stages = {a:Counter() for a in "CD"}
    layers = {a:Counter() for a in "CD"}
    pairs = {r:{} for r in ROOTS}
    for i, (root, arm) in enumerate(ORDER):
        fit, tc = unit("train", train["rows"][i], trained["rows"][i])
        terminal, sc = unit("score", score["rows"][i], scored["rows"][i])
        row, counts = recount(fit, terminal, charges[root], tc["trial"], sc["trial"])
        check(row == report["per_root"][str(root)][arm], "per-root recount")
        pairs[root][arm] = {k:row[k] for k in ("wins", "steps", "updates")}
        for j, trial in enumerate(terminal["trials"]):
            check(trial["scene_id"] == f"icml-b3/{root}/composition/{j}" and type(trial["success"]) is bool,
                  "terminal pairing")
            layers[arm][LAYERS[j//12]] += trial["success"]
        batches[arm].update(counts)
        stages[arm].update(row["channels"])
        for field in ("wins", "steps", "updates", "calls", "extended", "fallback", "reuse_attempt",
                      "train_seconds", "score_seconds"):
            totals[arm][field] += row[field]
        totals[arm]["before"] += row["retention"][0]
        totals[arm]["after"] += row["retention"][1]
    for arm in "CD":
        actual = report["arms"][arm]
        check(all(isclose(val, actual[k], abs_tol=1e-8) for k, val in totals[arm].items() if k not in ("before","after"))
              and actual["retention"] == [totals[arm]["before"], totals[arm]["after"]]
              and dict(stages[arm]) == actual["channels"] and isclose(actual["rate"], actual["wins"]/1152, rel_tol=1e-14)
              and actual["skill_steps"] == actual["steps"]-stages[arm]["probe"], "arm totals")
    wins = [(r["D"]["wins"]-r["C"]["wins"])/24 for r in pairs.values()]
    steps = [r["C"]["steps"]-r["D"]["steps"] for r in pairs.values()]
    success, cost = paired(wins), paired(steps)
    verify_interval(success, report["success_D_C"])
    verify_interval(cost, report["steps_C_D"])
    total_ci = None if cost["ci95"] is None else [x*48 for x in cost["ci95"]]
    unique = sum(totals[a]["steps"] for a in "CD") - sum(charges.values())
    check(unique == report["unique_physical_steps"] and sum(steps) == report["total_steps_C_D"]
          and report["updates_C_D"] == totals["C"]["updates"]-totals["D"]["updates"] and
          (report["total_ci95"] is None if total_ci is None else np.allclose(total_ci, report["total_ci95"])),
          "total costs")
    ni = success["lower975"] is not None and success["lower975"] > -1/24
    saves = ni and cost["lower975"] is not None and cost["lower975"] > 0
    check(ni == report["noninferior"] == report["step_test_open"] and saves == report["saves_steps"], "gates")
    return dict(score_audit=score_pin, analysis=report_pin, roots=len(pairs), totals=totals, steps=stages,
                trials=batches, layer_wins=layers, success_D_C=success, steps_C_D=cost, total_ci95=total_ci,
                total_steps_C_D=sum(steps), unique=unique, noninferior=ni, saves_steps=saves,
                seconds=dict(train=train["elapsed"], train_audit=trained["elapsed"], score=score["elapsed"],
                             score_audit=scored["elapsed"]), per_root=pairs)


if __name__ == "__main__":
    print(json.dumps(crosscheck(*sys.argv[1:]), allow_nan=False, sort_keys=True))
