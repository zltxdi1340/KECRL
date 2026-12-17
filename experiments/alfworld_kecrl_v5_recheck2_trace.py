"""Public per-frame tracing for the v5 development recheck."""
from contextlib import ExitStack
from functools import wraps
import multiprocessing as mp
from unittest.mock import patch

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_acquisition import load
from src.environments.alfworld_kecrl_adapter_v1 import ALFWorldAdapter

TRACE = v5.ROOT/"logs/alfworld-kecrl-v5/recheck2-previous-trace"
OLD = v5.ROOT/"logs/alfworld-kecrl-v5/dev-recheck-2026-12-17"


def run_cell(config,key,bundle,output):
    packets=[]
    focus=None
    def wrap_episode(original, *args, **kwargs):
        nonlocal focus
        _,game,*_=args
        training=args[7] if len(args)>7 else kwargs.get("training",False)
        packet=dict(game=game,training=training,qualification=kwargs.get("qualification",False),steps=[])
        packets.append(packet)
        focus=packet
        try:
            result=original(*args,**kwargs)
            packet.update(success=result[0],counters=result[1],receipt=result[2])
            return result
        finally:
            focus=None
    def wrap_step(original, ep, command):
        result=original(ep,command)
        if focus is not None:
            obs=result.observation
            focus["steps"].append(dict(action=command,feedback=obs.text,reward=result.reward,
                done=result.terminated,truncated=result.truncated,
                facts=[[a.name,list(a.args),str(v.name)] for a,v in obs.facts
                       if v.name=="TRUE" and a.name in ("At","Holding","Heated","Cooled","Cleaned","Toggled")]))
        return result
    def decorate(original, hook):
        @wraps(original)
        def bound(*a,**kw):
            return hook(original,*a,**kw)
        return bound
    with ExitStack() as stack:
        for obj,name,hook in ((v5,"episode",wrap_episode),(ALFWorldAdapter,"step",wrap_step)):
            stack.enter_context(patch.object(obj,name,decorate(getattr(obj,name),hook)))
        result=v5.cell(config,key,bundle,False)
    v5.write(output,dict(result=result,episodes=packets))
    return result


def worker(args):
    i,config,key,bundle,expected=args
    path=TRACE/f"worker-{i:02d}"
    v5.sandbox(path)
    result=run_cell(config,key,bundle,path/"public.json")
    actual=[r["trace_sha256"] for r in result["evaluations"]]
    if actual!=expected:
        raise RuntimeError(f"prior trace hashes differ for {key}")
    print(key[1:], "matches previous", result["successes"],flush=True)


def main():
    config=v5.read(v5.CONFIG)
    v5.cpu(v5.SEED0)
    core=v5.input_bundle(v5.SEED0)
    bundle=(*core,load(v5.SEED0,core))
    keys=[("ER-CRL",0.),("Modular-Router",0.),("Full",0.),("Causal HRL",0.),
          ("Full",.2),("Unverified-Rule-Update",.2)]
    old=v5.read(OLD/"summary.json")
    TRACE.mkdir(exist_ok=False)
    jobs=[]
    for i,(arm,fp) in enumerate(keys):
        key=(v5.SEED0,arm,"default","trivalent",fp,0.)
        saved=next(r for r in old["cells"] if tuple(r["key"])==key)
        jobs.append((i,config,key,bundle,[r["trace_sha256"] for r in saved["evaluations"]]))
    with mp.get_context("spawn").Pool(len(jobs),maxtasksperchild=1) as pool:
        pool.map(worker,jobs)


if __name__=="__main__":
    main()
