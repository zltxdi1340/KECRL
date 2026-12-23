"""Independent, read-only cross-check after the A6 terminal audit. No ALFWorld import."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

CONFIG = Path(__file__).resolve().parents[1]/"configs"
BASE = Path("/data/zl202621/KECRL")
OUT = BASE/"results/icml-alf-v6-20261219"
LOG = BASE/"logs/icml-stage6-20261219"
FREEZE = "70043ce4a81100f20c712f4a9a5c6d8c90b635cefc6163a0299b02057164c300"
ROOTS = list(range(2026122101, 2026122141))
ARMS = ["Static","K-only","S-only","Full"]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stamp(obj):
    return sha256((json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()).hexdigest()


def read(path, pin, journal=False):
    require(path.resolve(strict=True) == path, "physical paths")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == pin, "receipt SHA")
    return [json.loads(row) for row in raw.splitlines()] if journal else json.loads(raw)


def seals(phase, audit_pin):
    audit = read(OUT/phase/"audit.json", audit_pin)
    seal = read(OUT/phase/"seal.json", audit["seal"])
    grant = read(CONFIG/f"icml_alf_v6_{phase}_release.json", seal["release"])
    require(grant["authorized"] is True and grant["terminal_access"] is (phase=="score")
            and grant["subjects"] == ROOTS and grant["phase"] == phase and grant["freeze"] == FREEZE
            and grant["prerequisite"] == seal["prior"] == audit["prior"], "release")
    for doc in (audit,seal):
        require(doc["freeze"] == FREEZE and doc["phase"] == phase
                and [r["root"] for r in doc["rows"]] == ROOTS,"cohort")
    require([stamp(row) for row in seal["rows"]] == [row["snapshot"] for row in audit["rows"]],"raw binding")
    return seal,audit


def unit(seal, index, role, parent):
    root = ROOTS[index]
    folder = OUT/seal["phase"]/str(root)
    ref = seal["rows"][index][role]
    raw = read(folder/f"{role}.json",ref["unit"])
    require(raw["root"] == root and raw["role"] == role and raw["parent"] == parent and
            raw["access"] == [FREEZE,seal["release"],seal["prior"]],"unit lineage")
    events = read(folder/f"{role}.jsonl",ref["events"],True)
    counts = Counter(row["op"] for row in events)
    data = raw["data"]
    require(counts == data["operations"] and counts["step"] == counts["feedback"] == data["cost"]["total"]
            and counts["adam"] == counts["updated"] and counts["enter"] == counts["exit"]
            == sum(data["cost"]["resets"].values()),"journal costs")
    return raw, events


def check_episodes(trials, events):
    it = iter(events)
    for t in trials:
        require(next(it) == dict(op="enter",game=t["game"],kind="reuse") and
                next(it)["op"] == "reset" and next(it)["op"] == "initial","wrong episode")
        commands = [d["chosen"] for d in t["decisions"] if d["requested"] == d["chosen"]]
        require(len(commands) == t["trace"]["steps"] <= 60,"step count")
        done = won = False
        h = sha256()
        for command in commands:
            require(not done and next(it) == dict(op="step",action=command),"dispatch mismatch")
            obs = next(it)
            require(obs["op"] == "feedback","feedback")
            done = obs["terminated"] or obs["truncated"]
            won = obs["terminated"] and obs["reward"] == 1
            h.update(repr((command,obs["text"],obs["reward"],obs["terminated"],obs["truncated"])).encode())
        require(next(it) == dict(op="exit") and h.hexdigest() == t["trace"]["trace_sha256"]
                and (not t["success"] or won) and type(t["success"]) is bool,"raw outcome")
    require(next(it,None) is None,"trailing events")


def interval(win_counts):
    x = np.asarray(win_counts,dtype=int)
    require(x.shape == (40,4) and np.all((0 <= x) & (x <= 8)), "paired counts")
    gap = (x @ np.array([1,-1,-1,1]))/8
    ci = None if np.ptp(gap) == 0 else list(map(float,stats.t.interval(.95,39,loc=gap.mean(),scale=stats.sem(gap))))
    return dict(mean=float(gap.mean()),ci95=ci,synergy=ci is not None and ci[0] > 0,
                distribution=dict(Counter(map(str,gap))))


def review(score_pin, result_pin):
    frozen = read(CONFIG/"icml_alf_freeze_v6.json",FREEZE)
    score, audited = seals("score",score_pin)
    train, learned = seals("train",score["prior"])
    report = read(LOG/"analysis.json",result_pin)
    require(train["prior"] is None and report["freeze"] == FREEZE and report["train_audit"] == score["prior"]
            and report["score_audit"] == score_pin and report["n"] == 40 and report["episodes"] == 1280,
            "analysis provenance")
    panel = read(BASE/"results/icml-alf-panel-v5-20261219/panel.json",frozen["identity"])
    games = [g for f in (417,428,419,430) for g in panel["scenes"][str(f)]]
    require(len(set(games)) == len(games) == 8,"fixed panel")
    totals = {a:Counter() for a in ARMS}
    counts, gates = Counter(), [Counter(),Counter()]
    wins, roots = [], []
    for idx,root in enumerate(ROOTS):
        ref = train["rows"][idx]
        fit, updates = unit(train,idx,"fit",None)
        qual,_ = unit(train,idx,"qualification",ref["fit"]["unit"])
        terminal,events = unit(score,idx,"score",stamp(ref))
        require(fit["pid"] != qual["pid"] and audited["rows"][idx]["train"] == stamp(ref)
                and learned["rows"][idx]["votes"] == 30, "independence")
        t,q,s = fit["data"],qual["data"],terminal["data"]
        require(t["prep"]["pair"] == [True,True] and t["stream"]["root"] == root,"evidence")
        adam = Counter(e["spi"] for e in updates if e["op"] == "adam" and e["lr"] == .003)
        require(adam == Counter({**{name:24 for name in frozen["order"][:-1]}, "prior":1})
                and t["operations"]["updated"] == 97, "Adam logs")
        counts.update(t["cost"]["steps"])
        counts.update(q["cost"]["steps"])
        counts.update(s["cost"]["steps"])
        counts.update(adam)
        for setting,bank in enumerate(q["gates"]):
            require(set(bank) == set(frozen["order"]), "skills")
            for name,gate in bank.items():
                votes = gate["votes"]
                require([v["floor"] for v in votes] == [416,421,427] and all(v["result"] in
                        ("success","failure") for v in votes), "floors")
                yes = sum(v["result"] == "success" for v in votes)
                digest = sha256(bytes.fromhex(t["fits"][setting]["weights"][name])).hexdigest()
                require(digest == gate["sha"] and gate["registered"] == (digest if yes>=2 else None),"gate")
                gates[setting][name] += int(yes>=2)
                gates[setting][name+"/votes"] += yes
        combined = [trial for a in ARMS for trial in s["arms"][a]["trials"]]
        check_episodes(combined,events)
        record = report["per_root"][idx]
        require(record["root"] == root, "root order")
        row = []
        for i,arm in enumerate(ARMS):
            trials = s["arms"][arm]["trials"]
            require([x["game"] for x in trials] == games and s["arms"][arm]["withdrawn"] ==
                    (["countertop"] if i%2 else []),"panel or K status")
            pre = t["cost"]["total"] + q["preparation"] + q["steps"][i//2]
            cost = sum(x["trace"]["steps"] for x in trials)
            outcomes = [x["success"] for x in trials]
            n = sum(outcomes)
            row.append(n)
            require(n == record["arms"][arm]["wins"] and cost+pre == record["arms"][arm]["charged_steps"]
                    and cost <= 480 and pre <= 47520,"per-root totals")
            totals[arm].update(wins=n,countertop=sum(outcomes[:4]),toilet=sum(outcomes[4:]),
                               terminal_steps=cost,charged_steps=cost+pre,blocks=s["arms"][arm]["blocks"])
        wins.append(row)
        roots.append(dict(root=root,wins=row,interaction=(row[0]-row[1]-row[2]+row[3])/8))
    result = interval(wins)
    expected = report["interaction"]
    require(result["synergy"] == expected["synergy"] and abs(result["mean"]-expected["mean"]) < 1e-12
            and (expected["ci95"] is None if result["ci95"] is None else
                 np.allclose(result["ci95"],expected["ci95"],atol=1e-12,rtol=0)),"paired analysis")
    for arm,summary in totals.items():
        require(all(report["arms"][arm][k] == n for k,n in summary.items() if k != "blocks"), "arm totals")
    require(sum(counts[k] for k in ("probe","training","qualification","reuse")) == report["physical"]
            and sum(r["charged_steps"] for r in totals.values()) == report["charged"], "cost totals")
    return dict(score_audit=score_pin,analysis=result_pin,arms=totals,gates=gates,actual=counts,
                interaction=result,roots=roots)


if __name__ == "__main__":
    print(json.dumps(review(*sys.argv[1:]),sort_keys=True,allow_nan=False))
