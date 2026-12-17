"""Read v5 paired seals and export the factorial and continual-learning results."""
import argparse
from collections import defaultdict
from itertools import product
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from experiments.alfworld_kecrl_v5_seals import (
    CHANNELS, DEFAULT_ORDER, GRADIENTS, digest, payload, read_seal, validate_stage2,
)

ARMS=("Static","K-only","S-only","Full")
CONTRASTS={
    "K_at_S0":(-1,1,0,0),"K_at_S1":(0,0,-1,1),"S_at_K0":(-1,0,1,0),"S_at_K1":(0,-1,0,1),
    "interaction":(1,-1,-1,1),"Full_vs_Static":(-1,0,0,1),"K_only_vs_S_only":(0,1,-1,0),
}


def infer(differences, draws=10000):
    values=np.asarray(differences,dtype=float)
    if len(values)!=10:
        raise ValueError("paired factorial inference requires exactly ten preregistered seeds")
    weights=np.asarray(list(product((-1,1),repeat=len(values))))
    observed=float(values.mean())
    p=float(np.mean(np.abs(weights@values/len(values)) >= abs(observed)-1e-12))
    rng=np.random.default_rng(20261217)
    boot=values[rng.integers(len(values),size=(draws,len(values)))].mean(axis=1)
    return dict(difference=observed, exact_p=p, ci95=np.quantile(boot,[.025,.975]).tolist(),sign_configurations=1024,
                bootstrap_draws=draws, paired_values=values.tolist())


def holm(rows):
    maxima=0.
    ordered=sorted(rows,key=lambda key:rows[key]["exact_p"])
    for index,key in enumerate(ordered):
        entry=rows[key]
        maxima=max(maxima,(len(ordered)-index)*entry["exact_p"])
        entry["holm_p"]=min(maxima,1.)


def learning(rows):
    slots=defaultdict(list)
    for row in rows:
        slots[row["slot_id"]].append(row)
    out={}
    for slot,items in sorted(slots.items()):
        online=mean(row["online_success"] for row in items)
        final=mean(row["terminal_success"] for row in items)
        out[slot]=dict(online=online,terminal=final,forgetting=max(0.,online-final),bwt_sr=final-online,
                       bwt_steps=mean(row["online_steps"]-row["terminal_steps"] for row in items),
                       lost_successes=sum(row["online_success"] and not row["terminal_success"] for row in items),
                       gained_successes=sum(row["terminal_success"] and not row["online_success"] for row in items),
                       online_steps=sum(row["online_steps"] for row in items),
                       terminal_steps=sum(row["terminal_steps"] for row in items))
    n=sum(row["online_success"] for row in rows)
    losses=sum(value["lost_successes"] for value in out.values())
    return dict(slots=out,online_success=mean(r["online_success"] for r in rows),
                terminal_success=mean(r["terminal_success"] for r in rows),
                online_success_lost=losses, retention=(n-losses)/n if n else None,
                forgetting=mean(row["forgetting"] for row in out.values()),
                bwt_sr=mean(row["bwt_sr"] for row in out.values()),
                bwt_steps=mean(row["bwt_steps"] for row in out.values()),
                online_steps=sum(r["online_steps"] for r in rows),
                terminal_steps=sum(r["terminal_steps"] for r in rows))


def s1_linkage(raw, seeds):
    if raw is None:
        return {"status":"pending", "prior_version=0":None, "prior_version>=1":None}
    if sorted(raw["seeds"])!=list(seeds) or raw["profile_budget"] is not None:
        raise ValueError("S1 must contain all shared seeds and the full adaptation grid")
    rows={}
    for entry in raw["results"]:
        for r in entry["rows"]:
            key=entry["seed"],entry["feature"],entry["family"],entry["evolved"],r["spi"],r["k"]
            if key in rows:
                raise ValueError("duplicated S1 outcome")
            rows[key]=r
    if len(rows)!=len(seeds)*2*2*12*6 or {k[1] for k in rows}!={"Round 2","词元"}:
        raise ValueError("incomplete ten-seed S1 matrix")
    per=defaultdict(lambda: defaultdict(list))
    for (seed,feature,family,evolved,spi,k), row in rows.items():
        if not evolved or k!=0:
            continue
        curve=lambda e:[rows[seed,feature,family,e,spi,step] for step in (0,1,2,4,8,12)]
        evolved_curve,cold=curve(True),curve(False)
        first=lambda rs:next((r["k"] for r in rs if r["passed"]),13)
        group="prior_version=0" if row["version"]==0 else "prior_version>=1"
        per[group][seed,feature].append((int(row["passed"])-int(cold[0]["passed"]),
                                         (row["query"]-cold[0]["query"])/2,first(cold)-first(evolved_curve)))
    result={"status":"bound","sha256":digest(raw),"right_censored_update_code":13}
    for group in ("prior_version=0","prior_version>=1"):
        result[group]={}
        for feature in sorted({f for _,f in per[group]}):
            values=[list(map(mean,zip(*per[group][seed,feature],strict=True))) for seed in seeds]
            result[group][feature]={
                "qualification_gain_k0":infer([v[0] for v in values]),
                "query_gain_k0":infer([v[1] for v in values]),
                "first_qualifying_updates_saved":infer([v[2] for v in values]),
            }
        if not result[group]:
            raise ValueError("S1 prior-version stratum missing")
    return result


def summarize(pairs, seeds, s1=None):
    seeds=tuple(seeds)
    if len(seeds)!=10 or len(set(seeds))!=10 or list(seeds)!=sorted(seeds):
        raise ValueError("ordered ten-seed binding required")
    conditions=defaultdict(dict)
    cells=[]
    for stage1,stage2 in pairs:
        validate_stage2(stage1,stage2)
        seed,method,order,mode,fp,missing=stage1["key"]
        key=tuple(stage1["key"])
        if key in conditions[order,mode,fp,missing]:
            raise ValueError("duplicated scoring cell")
        metrics=learning(stage2["pairs"])
        conditions[order,mode,fp,missing][key]=metrics,stage1,stage2
        cells.append(dict(key=list(key),**metrics,module_weights_unchanged=True,stage2_steps=stage2["scoring_physical_steps"]))
    factorial={}
    for order in ("default","reverse"):
        group=conditions[order,"trivalent",0.,0.]
        def matched(seed,arm):
            return group[seed,arm,order,"trivalent",0.,0.]
        for seed in seeds:
            rosters=[{(r["slot_id"],r["episode_id"]) for r in matched(seed,arm)[2]["pairs"]} for arm in ARMS]
            if any(roster!=rosters[0] for roster in rosters):
                raise ValueError("factorial arms must have a shared per-seed episode roster")
        arms={}
        for arm in ARMS:
            items=[matched(seed,arm) for seed in seeds]
            arms[arm]={metric:mean(item[0][metric] for item in items) for metric in
                       ("online_success","terminal_success","forgetting","bwt_sr","bwt_steps","online_success_lost")}
            for field in ("physical","protocol"):
                arms[arm][field]={k:mean(item[1][field][k] for item in items) for k in (*CHANNELS,"total")}
                arms[arm][field]["reuse"]+=mean(item[2]["scoring_physical_steps"] for item in items)
                arms[arm][field]["total"]+=mean(item[2]["scoring_physical_steps"] for item in items)
            for metric in (*GRADIENTS,"cross_slot_qualified_module_reuses"):
                arms[arm][metric]=mean(item[1][metric] for item in items)
            arms[arm]["stage2_reuse_steps"]=mean(item[2]["scoring_physical_steps"] for item in items)
            arms[arm]["retention_mean_on_defined_seeds"]=(
                mean(values) if (values:=[item[0]["retention"] for item in items if item[0]["retention"] is not None]) else None)
            arms[arm]["slot_bwt"]={slot:{metric:mean(item[0]["slots"][slot][metric] for item in items)
                                       for metric in ("forgetting","bwt_sr","bwt_steps","lost_successes","gained_successes")}
                                   for slot in items[0][0]["slots"]}
        tests={}
        for metric in ("terminal_success","online_success"):
            tests[metric]={label:infer([sum(coef*matched(seed,arm)[0][metric] for coef,arm in zip(w,ARMS,strict=True))
                                        for seed in seeds]) for label,w in CONTRASTS.items()}
            holm(tests[metric])
        impacts={}
        for metric in ("physical","protocol","target_gradient_updates","spt_source_gradient_updates","cross_slot_qualified_module_reuses"):
            def cost_for(seed, arm):
                _,stage1,stage2=matched(seed,arm)
                return stage1[metric]["total"]+stage2["scoring_physical_steps"] if metric in ("physical","protocol") else stage1[metric]
            impacts[metric]=infer([sum(w*cost_for(seed,arm) for arm,w in zip(ARMS,CONTRASTS["interaction"],strict=True)) for seed in seeds])
        holm(impacts)
        slot_order=DEFAULT_ORDER if order=="default" else DEFAULT_ORDER[::-1]
        earlier_samples=defaultdict(list)
        for seed in seeds:
            result,stage1,_=matched(seed,"Full")
            for scope,event in stage1["knowledge_guard_transitions"].items():
                if not event["final_guard_open"]:
                    continue
                for slot in slot_order[:slot_order.index(event["slot_id"])]:
                    effect=result["slots"][slot]
                    earlier_samples[scope,slot].append((effect["bwt_sr"],effect["bwt_steps"],effect["gained_successes"]))
        earlier=[dict(scope=scope,earlier_slot=slot,seeds_with_later_release=len(items),bwt_sr=mean(x[0] for x in items),
                      bwt_steps=mean(x[1] for x in items),gained_successes=mean(x[2] for x in items))
                 for (scope,slot),items in sorted(earlier_samples.items())]
        kt={}
        for treatment,baseline in (("K-only","Static"),("Full","S-only")):
            kt[f"{treatment}_vs_{baseline}"]={
                "online_success_gain":infer([matched(s,treatment)[0]["online_success"]-matched(s,baseline)[0]["online_success"] for s in seeds]),
                "terminal_success_gain":infer([matched(s,treatment)[0]["terminal_success"]-matched(s,baseline)[0]["terminal_success"] for s in seeds]),
                "online_reuse_steps_saved":infer([matched(s,baseline)[0]["online_steps"]-matched(s,treatment)[0]["online_steps"] for s in seeds]),
                "terminal_reuse_steps_saved":infer([matched(s,baseline)[0]["terminal_steps"]-matched(s,treatment)[0]["terminal_steps"] for s in seeds]),
            }
        factorial[order]=dict(arms=arms,inference=tests,cost_interactions=impacts,knowledge_fwt=kt,
                              earlier_slot_bwt_after_later_release=earlier)
    return dict(seeds=list(seeds),factorial=factorial,cells=cells,skill_fwt=s1_linkage(s1,seeds))


def tex(value):
    table=[]
    def block(title, columns, rows):
        return ["% "+title, r"\begin{tabular}{l"+"r"*(len(columns)-1)+"}",
                " & ".join(columns)+r" \\",r"\hline",*[" & ".join(map(str,row))+r" \\" for row in rows],r"\end{tabular}",""]
    pct=lambda n:f"{100*n:.2f}"
    num=lambda n:f"{n:.2f}"
    for order,data in value["factorial"].items():
        table+=block(order+" factorial success and total cost",("Arm",r"Online (\%)",r"Final (\%)","Physical","Billed","Target grad.","SPT grad.","Cross-slot reuse"),
                     [(arm,pct(r["online_success"]),pct(r["terminal_success"]),num(r["physical"]["total"]),num(r["protocol"]["total"]),
                       num(r["target_gradient_updates"]),num(r["spt_source_gradient_updates"]),num(r["cross_slot_qualified_module_reuses"])) for arm,r in data["arms"].items()])
        table+=block(order+" physical and protocol channels including paired scoring",("Arm and ledger","Probe","Train","Qual.","Reuse","Total"),
                     [(f"{arm} {ledger}",*(num(r[ledger][name]) for name in (*CHANNELS,"total")))
                      for arm,r in data["arms"].items() for ledger in ("physical","protocol")])
        table+=block(order+" paired factorial tests",("Contrast","Diff. (pp)","CI low","CI high","Exact p","Holm p"),
                     [(name.replace("_",r"\_"),pct(r["difference"]),*(pct(x) for x in r["ci95"]),f"{r['exact_p']:.5f}",f"{r['holm_p']:.5f}")
                      for name,r in data["inference"]["terminal_success"].items()])
        table+=block(order+" forgetting and BWT, checked invariant Module weights",("Arm","Forgetting (pp)","BWT (pp)","BWT steps","Lost",r"Retention (\%)"),
                     [(arm,pct(r["forgetting"]),pct(r["bwt_sr"]),num(r["bwt_steps"]),num(r["online_success_lost"]),
                       pct(r["retention_mean_on_defined_seeds"]) if r["retention_mean_on_defined_seeds"] is not None else "--") for arm,r in data["arms"].items()])
        table+=block(order+" per-slot BWT and forgetting",("Arm / Slot","BWT (pp)","BWT steps","Forget (pp)","Lost","Gained"),
                     [(f"{arm} / {slot}",pct(r["bwt_sr"]),num(r["bwt_steps"]),pct(r["forgetting"]),num(r["lost_successes"]),num(r["gained_successes"]))
                      for arm,summary in data["arms"].items() for slot,r in summary["slot_bwt"].items()])
        table+=block(order+" cost interactions",("Cost","I","CI low","CI high","Exact p","Holm p"),
                     [(name.replace("_",r"\_"),num(r["difference"]),*(num(x) for x in r["ci95"]),f"{r['exact_p']:.5f}",f"{r['holm_p']:.5f}")
                      for name,r in data["cost_interactions"].items()])
        table+=block(order+" earlier-slot BWT in runs with a later open-prior release",("Scope / earlier slot","Seeds","BWT (pp)","BWT steps","Gained"),
                     [(f"{r['scope']} / {r['earlier_slot']}",r["seeds_with_later_release"],pct(r["bwt_sr"]),num(r["bwt_steps"]),num(r["gained_successes"]))
                      for r in data["earlier_slot_bwt_after_later_release"]])
        table+=block(order+" knowledge FWT",("Contrast","Online gain (pp)","Final gain (pp)","Online steps saved","Final steps saved"),
                     [(name.replace("_",r"\_"),pct(r["online_success_gain"]["difference"]),pct(r["terminal_success_gain"]["difference"]),
                       num(r["online_reuse_steps_saved"]["difference"]),num(r["terminal_reuse_steps_saved"]["difference"])) for name,r in data["knowledge_fwt"].items()])
    rows=[]
    for group in ("prior_version=0","prior_version>=1"):
        for feature,r in (value["skill_fwt"].get(group) or {}).items():
            rows.append((group.replace("_",r"\_"),"Token" if feature=="词元" else feature,
                         pct(r["qualification_gain_k0"]["difference"]),pct(r["query_gain_k0"]["difference"]),
                         num(r["first_qualifying_updates_saved"]["difference"])))
    table+=block("bound S1 cross-SPI transfer",("Prior version","Features","Qual. gain (pp)","Query gain (pp)","Updates saved"),
                 rows or [("0 or $\\geq$1","pending","--","--","--")])
    return "\n".join(table)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index",type=Path,required=True)
    parser.add_argument("--s1",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="":
        raise PermissionError("the v5 export is CPU-only")
    allowed=Path(__file__).absolute().parents[1]/"logs/alfworld-kecrl-v5"
    def physical(path):
        path=path.absolute()
        if not path.is_relative_to(allowed) or path.resolve(strict=False)!=path:
            raise PermissionError("v5 report paths must be within the physical v5 output tree")
        return path
    index=json.loads(physical(args.index).read_bytes())
    records=[(read_seal(physical(Path(row["stage1"])),row["stage1_sha256"]),
              read_seal(physical(Path(row["stage2"])),row["stage2_sha256"])) for row in index["cells"]]
    s1=None
    if args.s1:
        raw=physical(args.s1).read_bytes()
        from hashlib import sha256
        if sha256(raw).hexdigest()!=index.get("s1_sha256"):
            raise ValueError("unbound S1 supplement")
        s1=json.loads(raw)
    value=summarize(records,index["seeds"],s1)
    out=physical(args.output)
    out.mkdir(parents=True,exist_ok=False)
    with (out/"summary.json").open("xb") as f:
        f.write(payload(value))
    with (out/"tables.tex").open("x") as f:
        f.write(tex(value))


if __name__=="__main__":
    main()
