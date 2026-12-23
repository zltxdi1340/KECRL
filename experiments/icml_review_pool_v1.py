"""Can a single pooled two-example update reproduce the A6 evolved prior? No environment calls."""
from pathlib import Path
import os
import sys
import tempfile
import json
from unittest.mock import patch

from experiments import icml_alf_v6 as b
from experiments.alfworld_kecrl_skills_v1 import policy_loss

core,c,v,a=b.core,b.c,b.v,b.a
TA="1d925b123aa7a6ee3162cc06583bb3e1131d393d0a9e80d1d66a3da16eb770a4"
F="70043ce4a81100f20c712f4a9a5c6d8c90b635cefc6163a0299b02057164c300"


def compare():
    train,audit=b.audited("train",F,TA)
    jobs,files=[],set()
    for i,r in enumerate(c.ROOTS):
        t,q=b.training_pair(r,train["rows"][i])
        spec,_,pins=b.specs(r)
        journals=[json.loads(s) for s in b.paths("fit",r)[1].read_bytes().splitlines()]
        jobs.append((r,t["data"],spec,journals))
        files.update([spec["probe"],*spec["stream"]["sources"]])
    # Only byte-hashing the three acquisition games is required on replay.
    b.isolated(files,pins)
    rows=[]
    for r,t,spec,journal in jobs:
        allowed={g:["training","probe"] for g in [*spec["stream"]["sources"],spec["stream"]["support"],spec["probe"]]}
        replay=core.Journal(allowed,47520,replay=journal)
        with patch.object(v,"native",replay.open),patch.object(a.acq,"native",replay.open):
            meta,sources,ordinary,keys=core.prepare(spec,replay.book)
        core.same(meta,t["prep"],"source identity")
        seed=t["stream"]["policy_seed"]
        for j,row in enumerate(t["fits"]):
            core.inspect_fit(row,seed,bool(j),keys,replay)
        core.same(replay.finish()["cost"],t["cost"],"archive cost")
        raw,wanted=[bytes.fromhex(f["weights"][c.TARGET]) for f in t["fits"]]
        model=a.BoundPolicy.from_frozen(raw,core.CPU)
        optimizer=core.torch.optim.Adam(model.parameters(),lr=.003)
        optimizer.zero_grad()
        policy_loss(model,sources).backward()
        optimizer.step()
        target=core.actor(wanted)
        delta=max(float((x.detach()-y).abs().max()) for x,y in zip(model.parameters(),target.parameters(),strict=True))
        rows.append(dict(root=r,examples=len(sources),matches=model.frozen()==wanted,max_abs=delta))
    return dict(formal=False,training_audit=TA,updates=40,physical_steps=0,rows=rows)


if __name__=="__main__":
    print(json.dumps(compare(),sort_keys=True,allow_nan=False))
