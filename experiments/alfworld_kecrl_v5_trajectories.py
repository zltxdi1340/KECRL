"""Prepare complete demonstrations from public ALFWorld interactions on training floors."""

from collections import Counter
from hashlib import sha256
import multiprocessing as mp

from experiments.alfworld_kecrl_planner_v1 import TaskGoal
from experiments.alfworld_kecrl_v4_control import atom, category, route
from experiments.alfworld_kecrl_v5_env import ROOT, native, public_commands, sandbox
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger, Truth

PREP = ROOT/"logs/alfworld-kecrl-v5/recheck2-public-trajectories"


def teacher(goal, obs, detector, available, tried, visits):
    preferred, exploration = route(goal,obs,detector,{"countertop","sidetable"})
    ready=[(rank,r) for rank,group in enumerate((preferred,exploration)) for r in group
           if r.command in available and (obs.facts,r.command) not in tried
           and obs.permits((*r.start,*r.hold))]
    if not ready:
        return None
    return min(ready,key=lambda item: (item[0], visits[item[1].receptacle] if item[0] else 0))[1]


def collect(args):
    index,game=args[:2]
    scratch=args[2] if len(args)>2 else PREP
    sandbox(scratch/f"worker-{index:02d}")
    ledger=InteractionLedger(60)
    actions=[]
    success=False
    with native(ledger,game,"training") as ep:
        obs=ep.reset("v5-public-demonstration")
        goal=TaskGoal.parse(obs.text)
        visits=Counter()
        tried=set()
        for _ in range(60):
            options=public_commands(obs,ep._detector,clean=obs)
            req=teacher(goal,obs,ep._detector,options,tried,visits)
            if req is None:
                break
            tried.add((obs.facts,req.command))
            step=ep.step(req.command)
            visits[req.receptacle]+=req.command.startswith("go to ")
            actions.append(dict(command=req.command,feedback=step.observation.text,
                                done=step.terminated,reward=step.reward))
            obs=step.observation
            if step.terminated or step.truncated:
                success=step.terminated and step.reward==1
                break
    return dict(game=game,success=success,actions=actions,physical_steps=ledger.total)


def build(seed, bundle, workers):
    from experiments import alfworld_kecrl_v5 as core
    games=[row["game"] for slot in bundle["plan"].values() for row in slot["training"]]
    if len(games)!=len(set(games)):
        raise ValueError("duplicate demonstration games")
    PREP.mkdir(exist_ok=False)
    with mp.get_context("spawn").Pool(workers,maxtasksperchild=1) as pool:
        records=pool.map(collect,enumerate(games))
    core.write(PREP/"records.json",dict(seed=seed,records=records))
    print(f"complete public demonstrations {sum(r['success'] for r in records)}/{len(records)}",flush=True)
    return records


def load(seed,bundle):
    from experiments import alfworld_kecrl_v5 as core
    data=core.read(PREP/"records.json")
    expected={r["game"] for slot in bundle["plan"].values() for r in slot["training"]}
    if data["seed"]!=seed or {r["game"] for r in data["records"]}!=expected or len(expected)!=len(data["records"]):
        raise PermissionError("demonstrations must match the exact training-fold roster")
    for r in data["records"]:
        if (r["physical_steps"]!=len(r["actions"]) or (r["success"] and
                (not r["actions"] or not r["actions"][-1]["done"] or r["actions"][-1]["reward"]!=1))):
            raise ValueError("native demonstration receipts are inconsistent")
    return data["records"]


if __name__=="__main__":
    from experiments import alfworld_kecrl_v5 as core
    core.cpu(core.SEED0)
    build(core.SEED0,core.input_bundle(core.SEED0)[0],14)
