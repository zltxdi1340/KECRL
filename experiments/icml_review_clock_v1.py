"""Held layout and task-clock stress check on frozen B4 banks. No training or release changes."""
from collections import Counter
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic
import sys

from experiments import icml_bridge_v4 as b
from experiments import icml_custody_v3 as custody

p, m, core, require = b.p,b.m,b.core,b.require
F = "ec62b9888fb5e24d30978731f83ceb9e44d0c5240e42af679f4272c97f49183f"
TA = "62a0e8d0800903fa12b522897ed7e653af53bd52b54a38dc5c5b0607a4790958"
SA = "9e00b60a90dfe89be59487f630184e5b803c51c1b993ddb2ea5f5eb959dac830"
BASE = b.OUT.parent/"icml-review-20261220"/"clock"
PLAN = BASE/"plan.json"
DOC = b.ROOT/"paper/icml-cn-20261220/clock-plan.md"
CLOCKS = ("original","physical")
KINDS = ("same","mirror","shift")


def layout(root,index,n,seed):
    kind=n//12
    variant=n//4%3
    facing=n%4
    rot=(index+kind+facing)%4
    tiles,stock,prefix,layer=p._template(p.COMPOSITION,"chain",n)
    if variant==1:
        tiles=[(-x,y,t) for x,y,t in tiles]
    if variant==2:
        tiles=[(-2,y,t) if (x,y)==(-1,2) else (x,y,t) for x,y,t in tiles]
    obstacles=[(*pos,"water") for pos in m.layouts.CORNERS[:3]]
    row=m.layouts.row_for(root,p.COMPOSITION,"chain",n,seed,variant,rot,facing,stock,tiles,prefix,layer,obstacles)
    row["scene_id"]=f"review-clock-v1/{root}/{n}"
    return row


def history():
    _,_,assets,used,opaque=custody.partition()
    old={k:{row[k] for row in opaque["identities"]} for k in opaque["identities"][0]}
    pairs=p.read(b.evidence.LOG/"pairs.json",b.PAIRS)
    # Only the already audited identity fields are needed to exclude each B4 role.
    for binding in pairs["rows"]:
        root=binding["root"]
        for role,digest in binding["identities"].items():
            if role.endswith("_producer"):
                source=role.removesuffix("_producer")
                raw=p.read(b.ALLOC/source/f"{root}.json",binding["identities"][source])
                require(custody.k.fingerprint(custody.r.producer_manifest(raw))==digest,"identity projection")
                continue
            data=p.read(b.ALLOC/role/f"{root}.json",digest)
            if role=="terminal":
                group=[(r,data["first_rgb"][r["scene_id"]]) for r in data["rows"]]
            elif role=="nonterminal":
                group=[(item["row"],item["first_rgb"]) for item in data]
            else:
                for item in data["scenes"]:
                    used["seed"].add(item["seed"])
                continue
            for row,frame in group:
                for field in ("family","seed","scene_id"):
                    used[field].add(row[field])
                used["first_rgb_sha256"].add(frame)
    return assets,used,old


def freeze():
    require(b.prior("score",F,SA)[0]["prerequisite"]==TA,"closed archive")
    assets,used,old=history()
    fingerprint=b.hashfile(Path(__file__))
    items={}
    for i,r in enumerate(b.B_ROOTS):
        rows,frames=[],{}
        for n in range(24):
            for salt in range(64):
                seed=int(sha256(f"review-clock-v1/{r}/{n}/{salt}".encode()).hexdigest(),16)%(2**31-2)+1
                row=layout(r,i,n,seed)
                frame=custody.reserve(row,assets,used,old)
                if frame:
                    break
            require(frame,"exhausted identity space")
            rows.append(row)
            frames[row["scene_id"]]=frame
        data=dict(rows=rows,first_rgb=frames)
        b.unpack(data,"score",r)
        items[str(r)]=data
    plan=dict(code=fingerprint,protocol=b.hashfile(DOC),formal=False,previous=F,train=TA,scenes=items,
              clocks=CLOCKS,geometries=KINDS,episodes=4608,step_cap=110592,root_pairs=48)
    BASE.mkdir(mode=0o700)
    return b.put(PLAN,plan)


def plan_for(pin):
    plan=p.read(PLAN,pin)
    require(plan["code"]==b.hashfile(Path(__file__)) and plan["protocol"]==b.hashfile(DOC)
            and plan["previous"]==b.hashfile(b.FREEZE)==F and plan["train"]==TA,"diagnostic pins")
    return plan


def run(pin,index,replay):
    require(0<=index<48,"root")
    plan=plan_for(pin)
    root=b.B_ROOTS[index]
    groups,frames=b.unpack(plan["scenes"][str(root)],"score",root)
    seal,audit=b.prior("train",F,TA)
    pairs=p.read(b.evidence.LOG/"pairs.json",b.PAIRS)
    binding=pairs["rows"][index]
    require(binding["root"]==root,"knowledge identity")
    view=pairs["projections"][binding["knowledge"]]
    trained={}
    for arm in "CD":
        j=b.ORDER.index((root,arm))
        t=b.read_unit("train",(root,arm),seal["rows"][j])
        require(b.audit_receipt("train",(root,arm),t)==audit["rows"][j],"frozen bank")
        trained[arm]=t
    folder=BASE/str(root)
    if replay:
        receipt=json.loads((folder/"seal.json").read_bytes())
        require(receipt["plan"]==pin and receipt["root"]==root,"replay scope")
        output=(folder/"audit.json").open("xb")
    else:
        folder.mkdir()
        output=(folder/"seal.json").open("xb")
    core.synth.cpu()
    b.boundary(folder,not replay)
    started=monotonic()
    hashes={}
    for arm in ("CD" if index%2==0 else "DC"):
        for clock in CLOCKS:
            uid=arm+"-"+clock
            path=folder/(uid+".json")
            journal=folder/(uid+".jsonl")
            saved=None
            if replay:
                require(b.hashfile(journal)==receipt["hashes"][uid]["events"],"journal")
                saved=p.read(path,receipt["hashes"][uid]["raw"])
            # Keep the dev4 support-free inference stack intact. Choose the repository's
            # physical-step composition function for the separate clock diagnostic.
            ctx=(core.override(core.kernel.witness,{"composition":core.e.composition})
                 if clock=="physical" else nullcontext())
            with ctx:
                data=core.phase_run("score",root,arm,"native",groups,frames,b.ASSETS,journal,
                                    saved=saved,view=view,training=trained[arm])
            require(all(("task_time_limit" in t)==(clock=="original") for t in data["trials"]),"clock mode")
            if not replay:
                b.put(path,data)
            hashes[uid]=dict(raw=b.hashfile(path),events=b.hashfile(journal))
    brief=dict(plan=pin,root=root,hashes=hashes)
    if replay:
        require(brief==receipt,"replay mismatch")
    output.write(p.canonical(brief))
    output.close()
    return dict(index=index,sha256=p.digest(p.canonical(brief)),seconds=monotonic()-started)


def analyze(pin):
    plan=plan_for(pin)
    summary={}
    for root in b.B_ROOTS:
        folder=BASE/str(root)
        raw=(folder/"audit.json").read_bytes()
        require(raw==(folder/"seal.json").read_bytes(),"seal")
        receipt=json.loads(raw)
        require(receipt["root"]==root and receipt["plan"]==pin and len(receipt["hashes"])==4,"cohort")
        counts={}
        for tag,ref in receipt["hashes"].items():
            require(b.hashfile(folder/(tag+".jsonl"))==ref["events"],"events")
            data=p.read(folder/(tag+".json"),ref["raw"])
            c=Counter()
            for row,t in zip(plan["scenes"][str(root)]["rows"],data["trials"],strict=True):
                require(t["scene_id"]==row["scene_id"] and t["arm"]==tag[0] and
                        t["kind"]==row["kind"] and len(t["trace"])<=24,"roster")
                c["n"]+=1
                c["steps"]+=len(t["trace"])
                c["wins"]+=t["success"]
                c[row["kind"]]+=t["success"]
                c[KINDS[row["twist"]]]+=t["success"]
                c["reason/"+str(t["reason"])]+=1
            counts[tag]=dict(c)
        summary[str(root)]=counts
    totals={}
    for tag in summary[str(b.B_ROOTS[0])]:
        acc=Counter()
        for r in summary.values():
            acc.update(r[tag])
        require(acc["n"]==1152,"missing scores")
        totals[tag]=dict(acc)
    return dict(plan=pin,aggregates=totals,roots=summary)


if __name__=="__main__":
    os.umask(0o077)
    cmd,*args=sys.argv[1:]
    if cmd=="freeze" and not args:
        print(freeze())
    elif cmd in ("run","audit") and len(args)==2:
        print(json.dumps(run(args[0],int(args[1]),cmd=="audit")))
    elif cmd=="analyze" and len(args)==1:
        print(json.dumps(analyze(args[0]),sort_keys=True))
    else:
        raise ValueError("action")
