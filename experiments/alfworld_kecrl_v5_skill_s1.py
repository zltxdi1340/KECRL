"""Use the v5 shared seeds and train-only native backend for the S1 supplement."""

import argparse
import multiprocessing as mp
from pathlib import Path
from time import monotonic

import torch

from experiments.alfworld_kecrl_v4_custody import prepared_science_sha
from experiments.alfworld_kecrl_v4_skill_s1_5seed import seed_stream, snapshot_candidates
from experiments.alfworld_kecrl_v5 import CONFIG, FREEZE, PREP, ROOT, SEED0, cpu, prepared_seed, qualify_model, read, write
from experiments.alfworld_kecrl_v5_env import sandbox
from experiments.alfworld_kecrl_v4_skill_efficiency_probe import POLICIES
from experiments.alfworld_kecrl_v4_skill_efficiency_probe import GRID
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger

CATALOGUE = ROOT/"logs/alfworld-kecrl-v1/v4-skill-probe/native/s1-scenes.json"


def shard(args):
    jobs,output,profile_budget=args
    sandbox(output)
    results=[]
    for seed,feature,family,evolve,stream in jobs:
        cpu(seed)
        started = monotonic()
        policy = POLICIES[feature]
        weights,updates = snapshot_candidates(seed,policy,family,evolve,[(item.position,item.lesson) for item in stream])
        ledger = InteractionLedger(6000)
        rows=[]
        for trial in stream:
            version, checkpoints = weights[trial.position]
            for k, checkpoint in checkpoints.items():
                if profile_budget is not None and k!=profile_budget:
                    continue
                model = policy.from_frozen(checkpoint,torch.device("cpu")).eval().requires_grad_(False)
                module = qualify_model(ledger,trial.key,model,trial.qualification,shared=False)
                hits = sum(model.select(r.observation,r.goal,r.actions)==r.goal.command for _,r in trial.query)
                rows.append(dict(spi=trial.spi,version=version,k=k,passed=module is not None,query=hits))
        results.append(dict(seed=seed,feature=feature,family=family,evolved=evolve,rows=rows,updates=updates,
                            ledger=ledger.snapshot(),seconds=monotonic()-started))
    return results


def run(output,workers,all_seeds,profile_budget=None):
    cpu()
    protocol = read(CONFIG)
    seeds = protocol["seeds"] if all_seeds else protocol["seeds"][:1]
    if sorted(POLICIES)!=sorted(protocol["s1"]["features"]) or tuple(protocol["s1"]["updates"])!=GRID:
        raise ValueError("S1 features or budgets diverge from the shared v5 protocol")
    source = read(CATALOGUE)["stream"]
    pins = read(FREEZE,"63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924")["prepared_seeds_science_sha256"]
    pool={}
    for seed in range(SEED0,SEED0+5):
        pool[seed]=read(PREP/f"{seed}.json")
        if prepared_science_sha(pool[seed]) != pins[str(seed)]:
            raise PermissionError("changed S1 public preparations")
    tasks=[]
    for seed in seeds:
        stream=seed_stream(seed,prepared_seed(seed,pool),source)
        for feature in POLICIES:
            for family in ("NavigateTo","ManipulateContainer","TransferObject"):
                subset=[item for item in stream if item.key.family==family]
                for evolve in (False,True):
                    tasks.append((seed,feature,family,evolve,subset))
    output.mkdir(parents=True,exist_ok=False)
    started=monotonic()
    with mp.get_context("spawn").Pool(workers,maxtasksperchild=1) as pool:
        results=pool.map(shard,[(tasks[k::workers],output/f"shard-{k}",profile_budget) for k in range(workers)])
    flattened=[item for group in results for item in group]
    if len(flattened)!=12*len(seeds):
        raise RuntimeError("incomplete S1 seed matrix")
    write(output/"summary.json",dict(seeds=seeds,elapsed=monotonic()-started,workers=workers,
                                     profile_budget=profile_budget,results=flattened))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=20)
    parser.add_argument("--all-seeds",action="store_true")
    parser.add_argument("--profile-budget",type=int,choices=GRID)
    args=parser.parse_args()
    out=args.output.absolute()
    if not out.is_relative_to(ROOT/"logs/alfworld-kecrl-v5") or out.resolve(strict=False)!=out or not 1<=args.workers<=20:
        raise PermissionError("v5 physical output path and worker limit required")
    run(out,args.workers,args.all_seeds,args.profile_budget)
