"""Post-A6 diagnostic. Opaque train-only identity inventory then public prefixes."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import tempfile

from experiments import icml_alf_core_v6 as old

a,c,v,check = old.a,old.c,old.v,old.check
HOME = c.DATA/"results/icml-review-20261220"
DOC = c.ROOT/"paper/icml-cn-20261220/supplement-plan.md"
PLAN, CASES = HOME/"inventory.json", HOME/"prefixes.json"
A5 = "4ba1487baf866ee62ff492d1041b3133705bbf0ea3cdc2938689d2c2e283fc75"
FLOORS = [206,201,202,203]
TEST = [207,211,212,217,220,222,223,227,228,230,316,318,320,321,323,324,327,429]


def inventory():
    a5 = c.read(c.FREEZE,A5)
    plan = c.read(c.PLAN,a5["reservation"])
    panel = c.read(c.PANEL,a5["panel"])
    blocked = set(plan["history"]["excluded"]) | set(sum(plan["roles"].values(),[]))
    prior,details = c.history()
    check(details == plan["history"], "old identity coverage")
    prior.update(plan["bindings"].values())
    prior.update(panel["bindings"].values())
    games, pins = {}, {}
    for p in a.TRAIN.glob("pick_and_place_simple-*-None-*/*/game.tw-pddl"):
        name = p.parent.parent.name
        floor = int(name.rsplit("-",1)[1])
        if floor in blocked or "Sliced" in name or name.split("-")[-2] in ("Drawer","Safe","Cabinet","GarbageCan"):
            continue
        games.setdefault(str(floor),[]).append(str(p.relative_to(v.V5)))
    check(set(map(int,games)) == set(FLOORS+TEST), "unplanned roster")
    for floor, pool in games.items():
        pool.sort(key=lambda path:(old.dev.sha(("review1/"+path).encode()),path))
        for game in (pool if int(floor) in FLOORS else pool[:1]):
            pin = c.digest(a.local_train(game))
            check(pin not in prior and pin not in pins.values(), "duplicate data")
            pins[game] = pin
    return dict(a5=A5, plan=c.digest(DOC), code=c.digest(Path(__file__)),
                games=games,pins=pins,roles=dict(preparation=FLOORS,test=TEST),formal=False)


def restrict(paths,pins):
    os.environ["ALFWORLD_DATA"] = str(v.V5)
    a.isolate([a.NATIVE_RUNTIME, *(a.local_train(g) for g in paths)],tempfile.mkdtemp(dir=c.DATA/"tmp"))
    for g in paths:
        check(c.digest(a.local_train(g)) == pins[g],"identity")
    v.cpu(2026122001)


def locate(game,ledger,kind):
    with v.native(ledger,game,kind) as env:
        obs=env.reset("public-search")
        goal=v.TaskGoal.parse(obs.text)
        places=a.acq.public_locations(obs)
        destinations=[r for r in places if v.category(r)==goal.destination_class]
        for r in places:
            if r in destinations or obs.turn > 52:
                continue
            path=["go to "+r]
            step=env.step(path[0])
            if step.terminated or step.truncated:
                return None
            obs=step.observation
            if env._detector.scope(r)=="openable_container" and obs.detect(v.atom("Open",r)) is v.Truth.FALSE:
                path.append("open "+r)
                step=env.step(path[-1])
                if step.terminated or step.truncated:
                    return None
                obs=step.observation
            objects=sorted(x.args[0] for x,val in obs.facts if x.name=="In" and x.args[1]==r
                           and v.category(x.args[0])==goal.object_class and val is v.Truth.TRUE)
            if objects and destinations:
                path += [f"take {objects[0]} from {r}", "go to "+destinations[0]]
                return a.Example(game,v.floor_of(game),tuple(path),"move",destinations[0],objects[0])
    return None


def prefixes(data,pin):
    names=[g for f in FLOORS for g in data["games"][str(f)]]
    restrict(names,data["pins"])
    rows,ledger={},v.InteractionLedger(3000)
    for f in FLOORS:
        kind="training" if f==206 else "qualification"
        for game in data["games"][str(f)]:
            case=locate(game,ledger,kind)
            if case and (row:=c.usable(ledger,c.TARGET,case,kind)):
                rows[str(f)]=row
                break
    return dict(inventory=pin,cases=rows,complete=len(rows)==4,cost=ledger.snapshot(),events=ledger.events)


def checked(pin):
    data=c.read(PLAN,pin)
    check(c.digest(DOC)==data["plan"] and c.digest(Path(__file__))==data["code"],"diagnostic binding")
    return data


if __name__=="__main__":
    if sys.argv[1:]==["inventory"]:
        data=inventory()
        print(json.dumps(dict(sha256=c.save(PLAN,data),test=len(TEST),identities=len(data["pins"]))))
    elif len(sys.argv)==3 and sys.argv[1]=="prefix":
        data=checked(sys.argv[2])
        with CASES.open("xb") as output:
            record=prefixes(data,sys.argv[2])
            output.write(c.encode(record))
            os.fchmod(output.fileno(),0o400)
        print(json.dumps(dict(sha256=old.sha(record),complete=record["complete"],cost=record["cost"])))
    else:
        raise ValueError("inventory | prefix PIN")
