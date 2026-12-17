"""Run the pre-freeze, single-seed native train audit with static CPU shards."""
import multiprocessing as mp
from time import monotonic

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_acquisition import load, PREPARED


OUT = v5.ROOT/"logs/alfworld-kecrl-v5/dev-recheck-2026-12-17"
WORKERS=20


def conditions():
    axes=[(m,"trivalent",0.,0.) for m in v5.METHODS]
    axes.extend(("Full",mode,fp,missing) for mode in ("trivalent","closed_world")
                for fp,missing in ((.20,0.),(0.,.10),(0.,.20)))
    axes.extend((m,"trivalent",fp,missing) for m in ("Unverified-Rule-Update","MTSGI","Static","Causal HRL")
                for fp,missing in ((.20,0.),(0.,.20)))
    return [(v5.SEED0, method, "default", mode, fp, missing) for method,mode,fp,missing in axes]


def main():
    v5.cpu(v5.SEED0)
    config=v5.read(v5.CONFIG)
    bundle=v5.input_bundle(v5.SEED0)
    acquired=load(v5.SEED0,bundle)
    if not acquired["closed_container"]:
        raise RuntimeError("no public closed negative controls")
    if OUT.resolve(strict=False)!=OUT:
        raise PermissionError("recheck requires physical SSD output")
    OUT.mkdir(parents=True,exist_ok=False)
    from hashlib import sha256
    v5.write(OUT/"execution.json",dict(seed=v5.SEED0,workers=WORKERS,settings=config["budget"],
             acquired={scope:len(acquired[scope]) for scope in ("closed_container","sidetable")},
             public_preparation_steps=acquired["public_preparation_steps"],
             prepared_sha256=sha256(PREPARED.read_bytes()).hexdigest()))
    keys=conditions()
    start=monotonic()
    with mp.get_context("spawn").Pool(WORKERS,maxtasksperchild=1) as pool:
        groups=pool.map(v5.process_shard,[(i,keys[i::WORKERS],config,{v5.SEED0:(*bundle,acquired)},OUT,False)
                                        for i in range(WORKERS)])
    cells={tuple(row["key"]):row for group in groups for row in group}
    if len(cells)!=len(keys) or cells.keys()!=set(keys):
        raise RuntimeError("incomplete static CPU shards")
    v5.write(OUT/"summary.json",dict(seconds=monotonic()-start,cells=[cells[k] for k in keys]))


if __name__=="__main__":
    main()
