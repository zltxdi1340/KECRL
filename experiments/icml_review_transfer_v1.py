"""A6 follow-up, exploratory. Closed gates are charged and remain in the denominator."""
from collections import Counter
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import sys
from time import monotonic
from unittest.mock import patch

from experiments import icml_review_cases_v1 as cases
from experiments import icml_alf_v6 as supervisor
from experiments.icml_alf_core_v6 import c, a, v, check, same, actor, key_of, dev, CPU, Journal, torch

HOME = cases.HOME
PLAN = HOME/"review-plan.json"
BANK = HOME/"candidates.json"
VOTES = HOME/"qualification.json"
GATE = HOME/"qualification-audit.json"
ARMS = ["cold", "prior", "cold1", "prior1", "binding"]
TRAIN = "1d925b123aa7a6ee3162cc06583bb3e1131d393d0a9e80d1d66a3da16eb770a4"
FREEZE = "70043ce4a81100f20c712f4a9a5c6d8c90b635cefc6163a0299b02057164c300"
PREFIX = "8548e13a36b4b642f649e22234320ccb31d179937efccc7545416398bb267e27"
RULE = b"public:move {obj} to {receptacle}:v1"


class Binding:
    def select(self, obs, req, commands):
        cmd = f"move {req.obj} to {req.receptacle}"
        check(req.key.operation == "move" and cmd in commands,"not publicly executable")
        return cmd


def inputs():
    prefix = c.read(cases.CASES,PREFIX)
    check(prefix["complete"],"case coverage")
    inventory = cases.checked(prefix["inventory"])
    parent,_ = supervisor.audited("train",FREEZE,TRAIN)
    return inventory,prefix,parent


def declaration():
    inv,prefix,seal = inputs()
    return dict(schema="review-v1",formal=False,original=FREEZE,training_audit=TRAIN,cohort=list(c.ROOTS),
                inventory=prefix["inventory"],prefix=PREFIX,arms=ARMS,qualification=cases.FLOORS[1:],
                test=cases.TEST,rule=dev.sha(RULE),prior_updates=1,extra_updates=1,lr=.003,
                max_steps=60,decision_cache="identical game, complete action sequence and length only",
                program=c.digest(Path(__file__)),threads=1,python=sys.version,torch=torch.__version__,
                evaluation_order="game then root then arm",knowledge=True,ordinary="cold")


def data_for(seal,i,root):
    ref=seal["rows"][i]
    fit,qual=supervisor.training_pair(root,ref)
    check(fit["root"]==root and fit["data"]["prep"]["pair"]==[True,True],"snapshot or witness")
    return fit["data"],qual["data"]


def prepare(inv,prefix,seal,output):
    case=a.Example(**prefix["cases"]["206"]["case"])
    parents=[data_for(seal,i,r)[0] for i,r in enumerate(c.ROOTS)]
    cases.restrict([case.game],inv["pins"])
    out=io.BytesIO()
    journal=Journal({case.game:["training"]},60,output=out)
    with patch.object(v,"native",journal.open):
        decision=a.lesson(case,journal.book)
    records=[]
    for r,fit in zip(c.ROOTS,parents,strict=True):
        v.cpu(fit["stream"]["policy_seed"])
        key=key_of(fit["keys"][c.TARGET])
        weights=[row["weights"][c.TARGET] for row in fit["fits"]]
        bank=dict(zip(ARMS[:2],weights))
        updates=[]
        if decision:
            check(decision.goal.key==key,"support key")
            for name,raw in zip(ARMS[2:4],weights,strict=True):
                model=a.BoundPolicy.from_frozen(bytes.fromhex(raw),CPU)
                optimizer=torch.optim.Adam(model.parameters(),lr=.003)
                from experiments.alfworld_kecrl_skills_v1 import policy_loss
                optimizer.zero_grad()
                policy_loss(model,[decision]).backward()
                optimizer.step()
                check(all(int(s["step"])==1 for s in optimizer.state.values()),"Adam")
                value=model.frozen()
                updates.append(dict(arm=name,lr=optimizer.param_groups[0]["lr"],sha=dev.sha(value)))
                bank[name]=value.hex()
        bank["binding"]=RULE.hex()
        records.append(dict(root=r,key=asdict(key),weights=bank,updates=updates))
    result=dict(fit_pid=os.getpid(),example=bool(decision),records=records,events=out.getvalue().decode(),
                **journal.finish())
    output.write(c.encode(result))
    return dict(candidates=len(records),support_ready=bool(decision),cost=result["cost"])


def policy(name,raw):
    if name == "binding":
        check(bytes.fromhex(raw)==RULE,"binding rule")
        return Binding()
    return actor(bytes.fromhex(raw))


def execute(env,case,key,controller):
    obs,req=v.contract_case(env,case)
    check(req and req.key==key and v.prepared_precondition(obs,req,False),"changed start")
    _,reason,result=v.dispatch(env,env._detector,obs,req,v.Candidate(key),controller.select,
                               policy_obs=v.Noise(0,"qualification").apply(obs))
    return dict(floor=case.floor,reason=reason,outcome="success" if reason=="success" else "failure",
                dispatched=result is not None)


def parse(events):
    rec=[json.loads(row) for row in events.splitlines()]
    check([r["op"] for r in rec[:3]]==["enter","reset","initial"] and rec[-1]=={"op":"exit"},"trial boundary")
    tape=[dict(reset=rec[1]["key"],text=rec[2]["text"])]
    for step,reply in zip(rec[3:-1:2],rec[4:-1:2],strict=True):
        check(step["op"]=="step" and reply["op"]=="feedback","missing feedback")
        tape.append(dict(action=step["action"],**{k:r for k,r in reply.items() if k!="op"}))
    return tape


def review_qualification(bank,trials,prefix):
    check([r["root"] for r in bank["records"]]==list(c.ROOTS),"root loss")
    results=[]
    for record in bank["records"]:
        report={}
        key=key_of(record["key"])
        for name,raw in record["weights"].items():
            controller=policy(name,raw)
            votes=[]
            for floor in cases.FLOORS[1:]:
                row=trials[str(floor)]
                case=a.Example(**prefix["cases"][str(floor)]["case"])
                events=parse(row["events"])
                check(json.loads(row["events"].splitlines()[0])==dict(op="enter",game=case.game,kind="qualification")
                      and len(events)==len(case.prefix)+2 and len(events)-1==row["cost"]["total"],"case identity")
                tape=dev.Tape(events)
                vote=execute(tape,case,key,controller)
                check(len(list(tape.rows))==int(not vote["dispatched"]),"unexpected action")
                votes.append(vote)
            passed=v.qualify(key,bytes.fromhex(raw),[(r["floor"],key,r["outcome"]) for r in votes])
            report[name]=dict(votes=votes,registered=passed.digest if passed else None)
        results.append(dict(root=record["root"],gates=report))
    return results


def qualify(inv,prefix,bank,output):
    names=[prefix["cases"][str(f)]["case"]["game"] for f in cases.FLOORS[1:]]
    check(bank["fit_pid"]!=os.getpid(),"independent process")
    cases.restrict(names,inv["pins"])
    key=key_of(bank["records"][0]["key"])
    trials={}
    for f in cases.FLOORS[1:]:
        case=a.Example(**prefix["cases"][str(f)]["case"])
        stream=io.BytesIO()
        j=Journal({case.game:["qualification"]},60,output=stream)
        with j.open(j.book,case.game,"qualification") as env:
            direct=execute(env,case,key,Binding())
        trials[str(f)]=dict(direct=direct,events=stream.getvalue().decode(),**j.finish())
    results=review_qualification(bank,trials,prefix)
    output.write(c.encode(dict(pid=os.getpid(),trials=trials,results=results)))
    return dict(roots=len(results),steps=sum(t["cost"]["total"] for t in trials.values()))


def gate(pin,bpin,vpin):
    bank=c.read(BANK,bpin)
    saved=c.read(VOTES,vpin)
    inv,prefix,seal=inputs()
    check(saved["pid"]!=bank["fit_pid"],"self-qualification")
    check(len(bank["records"])==40,"all roots required")
    for i,r in enumerate(c.ROOTS):
        record=bank["records"][i]
        fit,qualified=data_for(seal,i,r)
        check(all(qualified["gates"][0][n]["registered"] for n in supervisor.core.ORDER[:-1]),"ordinary modules")
        same(record["key"],fit["keys"][c.TARGET],"wrong contract")
        for j,n in enumerate(ARMS[:2]):
            check(fit["fits"][j]["weights"][c.TARGET]==record["weights"][n],"initial weights")
        same(record["updates"],[dict(arm=n,lr=.003,sha=dev.sha(bytes.fromhex(record["weights"][n])))
                                for n in (ARMS[2:4] if bank["example"] else [])],"optimizer metadata")
    replay=review_qualification(bank,saved["trials"],prefix)
    same(replay,saved["results"],"qualification replay")
    return dict(plan=pin,bank=bpin,votes=vpin,checked=600 if bank["example"] else 360,scoring=True)


def build_models(seal,bank,votes):
    models=[]
    for i,root in enumerate(c.ROOTS):
        fit,qualified=data_for(seal,i,root)
        shared=supervisor.core.restore(fit,qualified,0,supervisor.core.QUAL)
        target=key_of(fit["keys"][c.TARGET])
        shared.pop(target,None)
        check(len(shared)==4,"shared modules")
        for name in (ARMS if bank["example"] else ["cold","prior","binding"]):
            table=shared.copy()
            entry=votes["results"][i]["gates"][name]
            raw=bank["records"][i]["weights"][name]
            module=v.qualify(target,bytes.fromhex(raw),[(x["floor"],target,x["outcome"]) for x in entry["votes"]])
            check((module.digest if module else None)==entry["registered"],"gate replay")
            if module:
                table[target]=policy(name,raw)
            models.append((root,name,table,target in table))
    return models


def run_trial(game,root,table,record=None):
    output = io.BytesIO() if record is None else None
    journal=Journal({game:["reuse"]},60,output=output,replay=record)
    rules=a.Rules(True)
    rules.pair("countertop",True,True,406)
    with dev.explore.inspection():
        win,actions,trace=v.episode(journal.book,game,rules,None,table,v.Noise(root,game),60,opener=journal.open)
    check(trace["steps"]==journal.finish()["cost"]["total"],"trial charge")
    return dict(success=win,trace=trace,actions=actions),output.getvalue().decode() if output else None


def panel(pin,approval,floor,mode,output,backup):
    check(floor in cases.TEST,"unassigned floor")
    release=c.read(GATE,approval)
    check(release["scoring"] and release["plan"]==pin,"score before gate")
    inv,_,seal=inputs()
    bank=c.read(BANK,release["bank"])
    votes=c.read(VOTES,release["votes"])
    game=inv["games"][str(floor)][0]
    controllers=build_models(seal,bank,votes)
    saved=None
    if mode=="audit":
        saved=json.load((HOME/f"test-{floor}.json").open())
        check(saved["game"]==game and saved["gate"]==approval,"replay provenance")
    cases.restrict([] if saved else [game],inv["pins"])
    cache,rows,paths=[],[],[]
    if saved:
        paths=saved["paths"]
        cache=[[json.loads(x) for x in trace.splitlines()] for trace in paths]
    mapping={}
    for idx,(root,name,table,passed) in enumerate(controllers):
        matched=None
        if saved:
            matched=saved["rows"][idx]["path"]
            trial,_=run_trial(game,root,table,cache[matched])
        else:
            for j in dict.fromkeys([mapping.get(passed),*range(len(cache))]):
                if j is None:
                    continue
                try:
                    trial,_=run_trial(game,root,table,cache[j])
                except (ValueError,RuntimeError,StopIteration) as exc:
                    if not isinstance(exc,StopIteration) and str(exc) not in (
                            "step mismatch","unconsumed actions","generator raised StopIteration"):
                        raise
                    continue
                matched=j
                break
            if matched is None:
                trial,record=run_trial(game,root,table)
                matched=len(cache)
                paths.append(record)
                cache.append([json.loads(x) for x in record.splitlines()])
                backup.write(c.encode(dict(game=game,index=matched,record=record)))
                backup.flush()
            mapping[passed]=matched
        rows.append(dict(root=root,arm=name,registered=passed,path=matched,**trial))
    check(set(r["path"] for r in rows)==set(range(len(paths))),"orphan tape")
    data=dict(game=game,gate=approval,rows=rows,paths=paths,
              steps=sum(e["op"]=="step" for t in cache for e in t))
    if saved:
        same(data,saved,"terminal replay")
    output.write(c.encode(data if not saved else dict(sha=dev.sha(c.encode(saved)),floor=floor,rows=len(rows))))
    return dict(floor=floor,checked=len(rows))


def main(args):
    v.cpu(2026122001)
    mode,*rest=args
    if mode=="freeze" and not rest:
        supervisor.verify(FREEZE)
        return dict(sha256=c.save(PLAN,declaration()))
    pin,*params=rest
    same(declaration(),c.read(PLAN,pin),"change after review lock")
    inv,prefix,parent=inputs()
    if mode=="gate":
        return dict(sha256=c.save(GATE,gate(pin,*params)))
    if mode in ("test","audit"):
        approval,floor=params
        path=HOME/f"{mode}-{int(floor)}.json"
    else:
        path={"prepare":BANK,"qualify":VOTES}[mode]
    started=monotonic()
    with path.open("xb") as out:
        if mode=="prepare":
            brief=prepare(inv,prefix,parent,out)
        elif mode=="qualify":
            brief=qualify(inv,prefix,c.read(BANK,params[0]),out)
        else:
            if mode=="test":
                with (HOME/f"native-{floor}.jsonl").open("xb") as backup:
                    brief=panel(pin,approval,int(floor),mode,out,backup)
            else:
                brief=panel(pin,approval,int(floor),mode,out,None)
        out.flush()
        os.fsync(out.fileno())
        os.fchmod(out.fileno(),0o400)
    return dict(brief,seconds=monotonic()-started)


if __name__=="__main__":
    print(json.dumps(main(sys.argv[1:]),sort_keys=True))
