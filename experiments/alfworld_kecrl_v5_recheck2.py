"""Rerun the calibrated single-seed gate using only bound public training folds."""

import argparse
from hashlib import sha256
import multiprocessing as mp
from time import monotonic

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_acquisition import load, PREPARED
from experiments.alfworld_kecrl_v5_recheck import conditions
from experiments.alfworld_kecrl_v5_recheck2_trace import run_cell
from experiments.alfworld_kecrl_v5_seals import read_seal, stage1_body, write_seal
from experiments.alfworld_kecrl_v5_trajectories import load as demonstrations, PREP

OUT=v5.ROOT/"logs/alfworld-kecrl-v5/dev-recheck2-2026-12-17"
WORKERS=20
TRACE_ARMS={"ER-CRL","Modular-Router","Full","Unverified-Rule-Update","Causal HRL"}


def runner(args):
    worker, assignments, cfg, bundle=args
    path=OUT/f"worker-{worker:02d}"
    v5.sandbox(path)
    for i,key in assignments:
        cell_path=path/f"cell-{i:02d}.json"
        if key[1] in TRACE_ARMS and (key[4:] == (0.,0.) or key[4:] == (.2,0.)):
            row=run_cell(cfg,key,bundle,path/f"trace-{i:02d}.json")
        else:
            row=v5.cell(cfg,key,bundle,False)
        row["stage1_cost_sha256"]=write_seal(path/f"cost-{i:02d}.json",stage1_body(row))
        v5.write(cell_path,row)
        print(f"{i:02d} {key[1:]} {row['successes']}/24, {row['duration']:.2f}s",flush=True)


def assign(jobs, previous):
    profiles={tuple(row["key"]):row["duration"] for row in previous["cells"]}
    bins=[[] for _ in range(WORKERS)]
    loads=[0.]*WORKERS
    for i,key in sorted(jobs,key=lambda item:(-profiles[item[1]],item[0])):
        worker=min(range(WORKERS),key=lambda w:(loads[w],w))
        bins[worker].append((i,key))
        loads[worker]+=profiles[key]
    return [(w,rows) for w,rows in enumerate(bins) if rows]


def identity():
    sources=(v5.CONFIG,PREPARED,PREP/"records.json")
    return {str(p.relative_to(v5.ROOT)):sha256(p.read_bytes()).hexdigest() for p in sources}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--neural-only",action="store_true")
    group.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    v5.cpu(v5.SEED0)
    start=monotonic()
    cfg=v5.read(v5.CONFIG)
    core=v5.input_bundle(v5.SEED0)
    bundle=(*core,{**load(v5.SEED0,core),"trajectory_demonstrations":demonstrations(v5.SEED0,core[0])})
    keys=list(enumerate(conditions()))
    if OUT.resolve(strict=False)!=OUT:
        raise PermissionError("physical SSD output required")
    OUT.mkdir(exist_ok=not args.neural_only)
    binding=OUT/"binding.json"
    if not binding.exists():
        v5.write(binding,identity())
    if v5.read(binding)!=identity():
        raise ValueError("development input binding changed")
    if args.neural_only:
        jobs=[(i,k) for i,k in keys if k[1] in v5.NEURAL]
        assigned=[(WORKERS+i,[pair]) for i,pair in enumerate(jobs)]
    else:
        manifest=OUT/"neural-complete.json"
        reuse=set()
        if manifest.is_file():
            receipt=v5.read(manifest)
            for p,digest in receipt["hashes"].items():
                candidate=OUT/p
                if sha256(candidate.read_bytes()).hexdigest()!=digest:
                    raise ValueError("neural slice digest changed")
                reuse.add(tuple(v5.read(candidate)["key"]))
        recovery={}
        if args.resume:
            for path in sorted(OUT.glob("worker-*/cell-*.json")):
                row=v5.read(path)
                label=tuple(row["key"])
                seal=read_seal(path.with_name(path.name.replace("cell-","cost-")),row["stage1_cost_sha256"])
                if seal!=stage1_body(row) or label in recovery or label not in dict(keys).values():
                    raise ValueError("invalid completed-cell recovery receipt")
                recovery[label]=sha256(path.read_bytes()).hexdigest()
            reuse.update(recovery)
            completed_seconds=max(p.stat().st_mtime for p in OUT.glob("worker-*/cell-*.json"))-(
                OUT/"neural-complete.json").stat().st_mtime
            v5.write(OUT/"recovery.json",dict(reason="Fast Downward retained unlinked library mappings until worker exit",
                     recovered_cells=len(recovery),prior_symbolic_span_seconds=completed_seconds,hashes=list(recovery.values())))
        jobs=[(i,k) for i,k in keys if k not in reuse]
        assigned=assign(jobs,v5.read(v5.ROOT/"logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/summary.json"))
        if args.resume:
            assigned=[(w+30,j) for w,j in assigned]
    with mp.get_context("spawn").Pool(min(WORKERS,len(assigned)),maxtasksperchild=1) as pool:
        pool.map(runner,[(w,j,cfg,bundle) for w,j in assigned])
    elapsed=monotonic()-start
    if args.neural_only:
        raw=sorted(OUT.glob("worker-2?/cell-*.json"))
        v5.write(OUT/"neural-complete.json",dict(seconds=elapsed,hashes={str(p.relative_to(OUT)):sha256(p.read_bytes()).hexdigest() for p in raw}))
        return
    raw=sorted(OUT.glob("worker-*/cell-*.json"))
    cells=[v5.read(p) for p in raw]
    by_key={tuple(row["key"]):row for row in cells}
    if len(cells)!=len(keys) or set(by_key)!={k for _,k in keys}:
        raise ValueError("static CPU coverage mismatch")
    v5.write(OUT/"summary.json",dict(seconds=elapsed,cells=[by_key[k] for _,k in keys],
        paths={str(v5.read(p)["key"]):str(p.relative_to(OUT)) for p in raw}))


if __name__=="__main__":
    main()
