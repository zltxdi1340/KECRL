"""Machine-readable evidence tables for the Chinese ICML working draft. Aggregate archives only."""
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy import stats

BASE = Path("/data/zl202621/KECRL")
R,L = BASE/"results", BASE/"logs"
H,M = R/"icml-review-20261220",L/"icml-review-20261220"
PAPER=Path("paper/icml-cn-20261220")
J=L/"icml-stage6-20261219"
E=R/"icml-alf-v6-20261219"
B=R/"icml-bridge-v4-20261219"
ALIASES={
    "v5":Path("docs/evidence/alfworld-v5-formal-summary-2026-12-17.json"),
    "knowledge":R/"crafter-knowledge-formal-v2-native-20261203/independent-score-recovery-v3.json",
    "bridge_v1":L/"crafter-knowledge-skill-bridge-v1/formal-v1-recovery02/independent-audit.json",
    "bridge_v2":Path("logs/crafter-knowledge-skill-bridge-v2/formal-dev4-native-v2/independent-audits-v3/000001/audit.json"),
    "LIBERO":R/"libero-v3-final-statistics-20261206/summary.json",
    "RoboCasa":R/"robocasa365-close-drawer-v5-shared-gpu1-20261208-v1/public-stop-readback.json",
    "A6":J/"analysis.json","B4":L/"icml-stage5-20261219/analysis.json",
    "A6_check":J/"readback.json","A6_diagnostic":J/"diagnostic.json",
    "B4_check":L/"icml-stage5-20261219/check.json",
    "A_additional":H/"review-plan.json","A_pool":H/"pool.json","B_additional":H/"clock-analysis.json"}
PINS={}


def check(ok,message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p,pin=None):
    raw=Path(p).read_bytes()
    actual=hashlib.sha256(raw).hexdigest()
    check(pin is None or actual==pin,f"changed input {p}")
    PINS[str(p)]=actual
    return json.loads(raw)


def audit_lineage():
    for stage,day,stamp in [(5,19,"ac9b33291c68d237d7350addf9a3ea10205bc378aa11000def5b63a17b236bd1"),
                            (6,20,"0ea416dfcca13061240e918e44985f3011abf552d86a861af9325fbbf6e42f68")]:
        record=read(f"docs/evidence/icml-stage{stage}-2026-12-{day}.json",stamp)
        for name,sha in record["sha256"].items():
            check(digest(name)==sha,name)
    check(digest(ALIASES['bridge_v1'])=="c3246a708f7e884dfee11b917fe469d0a7ffae47847d99cee2dc5af8f94b8de7","v1 audit")


def sensitivity(x,seed):
    x=np.asarray(x,dtype=float)
    check(x.shape in [(40,),(48,)],"paired unit")
    def ci(z):
        d=stats.t.ppf(.975,len(z)-1)*stats.sem(z)
        return [float(z.mean()-d),float(z.mean()+d)] if d else None
    rng=np.random.default_rng(seed)
    boot=np.mean(rng.choice(x,(50000,len(x)),replace=True),axis=1)
    leave=[ci(np.delete(x,i))[0] for i in range(len(x))]
    return dict(n=len(x),mean=float(x.mean()),ci=ci(x),percentile95=np.quantile(boot,[.025,.975]).tolist(),
                leave_one_lower=[min(leave),max(leave)],npos=int(sum(x>0)),nneg=int(sum(x<0)),
                ties=int(sum(x==0)),seed=seed)


def sign_flip(values):
    x=np.array(values)
    return float(np.mean(np.abs(np.asarray(list(product([-1,1],repeat=len(x))))@x)>=abs(x.sum())-1e-10))


def holm(rows):
    rows=sorted(rows,key=lambda d:d["exact_p"])
    maximum=0.
    for i,row in enumerate(rows):
        p=sign_flip(row["paired_values"])
        check(abs(row["exact_p"]-p)<1e-10,"permutation")
        maximum=max(maximum,min(1.,p*(len(rows)-i)))
        check(abs(row["holm_p"]-maximum)<1e-10,"family error")


def historical(v,k,x,b,l,r):
    ssd=v["ssd_full_export"]
    full=read(ssd["path"],ssd["sha256"])
    for key in ("main_matrix","factorial","skill_fwt"):
        check(full[key]==v[key],"v5 summary mismatch")
    check(v["audit"]["audited_cells"]==510 and v["audit"]["terminal_rollouts"]==v["audit"]["online_rollouts"]==30600,"v5")
    matrix={}
    for order,arms in v["main_matrix"].items():
        matrix[order]={arm:sum(vals["terminal_hits"]) for arm,vals in arms.items()}
        check(len(arms)==10 and all(len(vals["terminal_hits"])==10 for vals in arms.values()),"v5 completeness")
        for family in v["factorial"][order]["inference"].values():
            holm(list(family.values()))
    s=v["skill_fwt"]
    holm([t for key in ("prior_version=0","prior_version>=1") for group in s[key].values() for t in group.values()])
    slots={}
    check(len(k["roots"])==len({r["root_seed"] for r in k["roots"]})==30,"knowledge cohort")
    for arm in k["roots"][0]["arms"]:
        rows=[u["arms"][arm] for u in k["roots"]]
        slots[arm]=dict(correct=sum(d["content"]["numerator"] for d in rows),
                        wins=sum(d["final_success_over_15"][0] for d in rows),
                        by_slot={key:sum(d["content"]["slots"][key]=="correct" for d in rows)
                                 for key in rows[0]["content"]["slots"]})
    check(k["analysis"]["primary"]["p"] is None and k["analysis"]["primary"]["ci95"] is None and
          len(set(k["analysis"]["primary"]["paired_root_values"].values()))==1,"knowledge zero variance")
    check(len(x["rows"])==48 and not any(t["successes"] for t in x["rows"]),"bridge v1")
    bridge={a:sum(row[a]["wins"] for row in b["per_root"].values()) for a in "ABCD"}
    for arm,hits in bridge.items():
        check(hits==b["arm"][arm]["wins"],"bridge v2 counts")
    for key,pair in b["paired"].items():
        left,right=key.split("-")
        differences=[u[left]["wins"]-u[right]["wins"] for u in b["per_root"].values()]
        positive=sum(y>0 for y in differences)
        test=stats.binomtest(positive,sum(y!=0 for y in differences))
        check(abs(test.pvalue-pair["sign_test"]["p_value"])<1e-10,"sign test")
    libero={}
    for name in ("validation","held_out"):
        arm=l["arm_summaries"][name]
        libero[name]={k:row["successes"] for k,row in arm.items()}
        for row in arm.values():
            check(sum(g["successes"] for g in row["tasks"].values())==row["successes"],"LIBERO tasks")
    matched={key:next(row for row in l["comparisons"][key] if row["left"].startswith("R_") and
                      row["right"].startswith("C_matched")) for key in ("validation","held_out","validation_held_out_300")}
    for row in matched.values():
        check(abs(stats.binomtest(row["only_left"],row["only_left"]+row["only_right"]).pvalue-row["mcnemar_p"])<1e-9,
              "paired McNemar")
    check(l["original_validation_passed"] is False and l["post_hoc_compute_matched"] is True,"original gate")
    return dict(v5=matrix,v5_noise={a:{mode:(t if mode=="clean" else t["success"])["mean"] for mode,t in values.items() if t is not None}
                for a,values in v["robustness"].items()},s1=s["prior_version>=1"],crafter=slots,
                bridge1=[sum(y["successes"] for y in x["rows"] if y["arm"]==a) for a in "ABCD"],
                bridge2=bridge,b2_pairs=b["paired"],libero=libero,matched=matched,
                robo=dict(n=len(r["trials"]),first=sum(t["first_within_hold"] is not None for t in r["trials"]),
                          stop=sum(t["self_stop_and_native_and_hold"] for t in r["trials"])))


def transfer(plan):
    gate=read(H/"qualification-audit.json","e7bb2cb2136fb22a230b0398b80e9d189000da35adafd40285c4437558f2b22d")
    check(digest(H/"review-plan.json")==gate["plan"] and gate["checked"]==600,"review qualification")
    inv=read(H/"inventory.json",plan["inventory"])
    prefix=read(H/"prefixes.json",plan["prefix"])
    bank=read(H/"candidates.json",gate["bank"])
    qualification=read(H/"qualification.json",gate["votes"])
    arms=plan["arms"]
    check(len(set(plan["cohort"]))==40 and len(set(plan["test"]))==18,"new cohort")
    summary={n:Counter() for n in arms}
    layer,physical={},Counter()
    for record,candidate in zip(qualification["results"],bank["records"],strict=True):
        for n,entry in record["gates"].items():
            check([v["floor"] for v in entry["votes"]]==[201,202,203],"new floors")
            wins=sum(t["outcome"]=="success" for t in entry["votes"])
            pin=hashlib.sha256(bytes.fromhex(candidate["weights"][n])).hexdigest()
            check(entry["registered"]==(pin if wins>=2 else None),"new qualification")
            summary[n].update(registered=int(wins>=2),votes=wins)
    for floor in plan["test"]:
        receipt=read(H/f"audit-{floor}.json")
        result=read(H/f"test-{floor}.json",receipt["sha"])
        check(receipt["rows"]==len(result["rows"])==200 and result["game"]==inv["games"][str(floor)][0],"test game")
        paths=[json.loads(line)["record"] for line in (H/f"native-{floor}.jsonl").read_bytes().splitlines()]
        check(paths==result["paths"],"native tapes")
        physical.update(steps=result["steps"],trajectories=len(paths))
        layer[floor]=Counter()
        for trial,(root,arm) in zip(result["rows"],product(plan["cohort"],arms),strict=True):
            check(trial["root"]==root and trial["arm"]==arm,"cohort order")
            events=[json.loads(t) for t in paths[trial["path"]].splitlines()]
            native_won=any(x["op"]=="feedback" and x["terminated"] and x["reward"]==1 for x in events)
            check(trial["success"]==native_won and native_won==trial["registered"],"decision relation")
            summary[arm].update(wins=trial["success"],steps=trial["trace"]["steps"],pairs=1)
            layer[floor][arm]+=trial["success"]
    return dict(arms=summary,floors=layer,physical=physical,
                extra_updates=sum(len(t["updates"]) for t in bank["records"]),
                setup=sum(t["cost"]["total"] for t in qualification["trials"].values())+
                      bank["cost"]["total"]+prefix["cost"]["total"])


def main():
    audit_lineage()
    d={name:read(p) for name,p in ALIASES.items()}
    hist=historical(*(d[key] for key in list(ALIASES)[:6]))
    a,b=d["A6"],d["B4"]
    ai=sensitivity([row["interaction"] for row in a["per_root"]],2026122001)
    rows=list(b["per_root"].values())
    benefit=sensitivity([(row["D"]["wins"]-row["C"]["wins"])/24 for row in rows],2026122002)
    saving=sensitivity([row["C"]["steps"]-row["D"]["steps"] for row in rows],2026122003)
    for signal,target in [(ai,a["interaction"]),(benefit,b["success_D_C"]),(saving,b["steps_C_D"])]:
        check(np.allclose(signal["ci"],target["ci95"],atol=1e-10,rtol=0),"frozen intervals")
    check(d["A6_check"]["analysis"]==digest(ALIASES["A6"]) and d["B4_check"]["analysis"]==digest(ALIASES["B4"]),"analysis")
    check(len(d["A_pool"]["rows"])==40 and all(r["matches"] and not r["max_abs"] for r in d["A_pool"]["rows"]),"pooled equivalence")
    supplement=transfer(d["A_additional"])
    clock=d["B_additional"]
    check(clock["plan"]=="cfa08d8be8b8998420e7b6e68bfa6ebb7086d7a5c740fa788bd60071f1eee622","clock")
    variants={}
    for mode in ("original","physical"):
        pairs=list(clock["roots"].values())
        vals=[(x["D-"+mode]["wins"]-x["C-"+mode]["wins"])/24 for x in pairs]
        variants[mode]=dict(sensitivity(vals,2026122004)) if len(set(vals))>1 else dict(mean=vals[0],ci=None)
    profiles=Counter()
    for raw in (B/"score").glob("*/unit.json"):
        for row in json.loads(raw.read_bytes())["trials"]:
            profiles[str((row["arm"],row["kind"],row["reason"],row["task_time_limit"]))]+=1
    check(sum(profiles.values())==2304,"B deadlines")
    bound=14/15-stats.norm.ppf(.975)*np.sqrt((14/15)*(1/15)/15)
    calibration=dict(normal_lower=bound,exact_equal_tail=stats.beta.ppf(.025,14,1),
                     exact_one_sided_95=stats.beta.ppf(.05,14,1),mechanism_posterior_gt_80=1-.8**14)
    return dict(historical=hist,A={k:x for k,x in a.items() if k!="per_root"},B={k:x for k,x in b.items() if k!="per_root"},
                observed=dict(A=ai,B1=benefit,B2=saving),pool_match=40,transfer=supplement,clock=clock["aggregates"],
                clock_deltas=variants,clock_failure=profiles,calibration=calibration,inputs=PINS)


if __name__=="__main__":
    print(json.dumps(main(),sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False))
