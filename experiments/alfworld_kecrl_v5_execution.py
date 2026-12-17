"""Two-stage CPU execution for a centrally signed v5 candidate."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
import signal
from time import monotonic

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v36_custody import landlock, runtime_imports
from experiments.alfworld_kecrl_v5_acquisition import load as additional_acquisition
from experiments.alfworld_kecrl_v5_env import NATIVE_RUNTIME, Noise, floor_of, native_file, sandbox
from experiments.alfworld_kecrl_v5_seals import DEFAULT_ORDER, read_seal, sha, stage1_body, stage2_body, validate_stage1, validate_stage2, write_seal
from experiments.alfworld_kecrl_v5_snapshots import SnapshotStore
from experiments.alfworld_kecrl_v5_trajectories import collect
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger

EXEC = v5.ROOT/"logs/alfworld-kecrl-v5/formal-2026-12-17"
CANDIDATE = v5.ROOT/"configs/alfworld_kecrl_v5_formal_freeze_2026-12-17.json"
WALL_CELL=4800
WALL_MATRIX=576000
SHARDS=20
TERMINAL_PER_SLOT=5


def physical(path,base):
    path=Path(path).absolute()
    if not path.is_relative_to(base):
        raise PermissionError("path is outside the permitted repository subtree")
    cursor=v5.ROOT
    for name in path.relative_to(v5.ROOT).parts:
        if name in (".",".."):
            raise PermissionError("path traversal")
        cursor/=name
        if cursor.is_symlink():
            raise PermissionError("a signed physical path cannot use a symlink")
    return path


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def signed(path,digest,base=v5.ROOT):
    path=physical(path,base)
    if path.stat().st_mode & 0o222:
        raise PermissionError("central bindings must be read-only")
    return read_seal(path,digest)


def authority(args):
    freeze=signed(CANDIDATE,args.freeze_sha)
    if freeze["schema"]!="alfworld-v5-formal-freeze-v1" or not all(freeze["development_gates"].values()):
        raise PermissionError("candidate did not pass the signed development checks")
    for filename,digest in freeze["dependencies"].items():
        if file_sha(physical(v5.ROOT/filename,v5.ROOT))!=digest:
            raise PermissionError(f"frozen dependency changed: {filename}")
    permit=signed(args.permit,args.permit_sha)
    scoring=args.stage in {"score","seal-score"}
    allowed={"schema","freeze_sha256","phase"}
    allowed|={"stage1_seal_sha256","roster_path","roster_sha256"} if scoring else set()
    if (set(permit)!=allowed or permit["schema"]!="alfworld-v5-central-permit-v1"
            or permit["freeze_sha256"]!=args.freeze_sha or permit["phase"]!=("score" if scoring else "train")):
        raise PermissionError("wrong central binding for this stage")
    cfg=v5.read(v5.CONFIG)
    keys=v5.matrix(cfg)
    if len(keys)!=510 or cfg["cpu"]["workers"]!=SHARDS:
        raise ValueError("frozen matrix coverage changed")
    return freeze,permit,cfg,keys


@contextmanager
def deadline(seconds=WALL_CELL):
    def expired(*_):
        raise TimeoutError("v5 cell wall budget exhausted")
    previous=signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0)
        signal.signal(signal.SIGALRM,previous)


def prepare(scope,seeds):
    out=scope/"preparation"
    out.mkdir(exist_ok=False)
    compile_dir=out/"scratch"
    compile_dir.mkdir()
    plans={}
    games=set()
    for seed in seeds:
        core=v5.input_bundle(seed)
        pinned=v5.read(CANDIDATE)["development_input_identities"][str(seed)]
        from experiments.alfworld_kecrl_v5_seals import digest
        if digest(core)!=pinned:
            raise ValueError("shared training inputs are not frozen")
        plans[seed]=[r["game"] for slot in core[0]["plan"].values() for r in slot["training"]]
        games.update(plans[seed])
    with mp.get_context("spawn").Pool(SHARDS,maxtasksperchild=1) as pool:
        rows=pool.map(collect,[(i,g,compile_dir) for i,g in enumerate(sorted(games))])
    by_game={row["game"]:row for row in rows}
    hashes={}
    for seed in seeds:
        target=out/f"{seed}.json"
        hashes[str(seed)]=write_seal(target,dict(seed=seed,records=[by_game[g] for g in plans[seed]]))
    write_seal(out/"seal.json",dict(seeds=hashes))


def train_bundles(scope,seeds,freeze):
    from experiments.alfworld_kecrl_v5_seals import digest
    prepared=scope/"preparation"
    manifest=v5.read(prepared/"seal.json")
    bundles={}
    for seed in seeds:
        core=v5.input_bundle(seed)
        if digest(core)!=freeze["development_input_identities"][str(seed)]:
            raise ValueError("training input hash changed")
        data=read_seal(prepared/f"{seed}.json",manifest["seeds"][str(seed)])
        games={r["game"] for slot in core[0]["plan"].values() for r in slot["training"]}
        if data["seed"]!=seed or {r["game"] for r in data["records"]}!=games or len(data["records"])!=len(games):
            raise PermissionError("prepared demonstration crossed scene roles")
        extra={**additional_acquisition(seed,core),"trajectory_demonstrations":data["records"]}
        bundles[seed]=(*core,extra)
    return bundles


def train_one(scope,index,key,config,bundle):
    scratch=scope/"train"/f"{index:03d}"
    scratch.mkdir(exist_ok=False)
    store=SnapshotStore(scratch/"weights")
    store.root.mkdir()
    snapshots={}
    def capture(slot,rules,actor,models):
        snapshots[slot]=store.save(rules,actor,models)
    sandbox(scratch)
    with deadline():
        row=v5.cell(config,key,bundle,False,snapshot=capture)
    if set(snapshots)!=set(DEFAULT_ORDER):
        raise RuntimeError("incomplete online snapshots")
    seal=stage1_body(row)
    store.module_receipts(seal["module_sha256"])
    cost=write_seal(scratch/"cost.json",seal)
    states=write_seal(scratch/"snapshots.json",snapshots)
    floors={floor_of(row["game"]) for slot in bundle[0]["plan"].values() for entries in slot.values() for row in entries}
    floors.update(floor_of(row["game"]) for row in bundle[1].values())
    floors.update(floor_of(row["game"]) for entries in bundle[2].values() for row in entries)
    for label in ("sidetable","closed_container"):
        floors.update(floor_of(row["game"]) for row in bundle[3].get(label,()))
    write_seal(scratch/"cell-seal.json",dict(key=list(key),cost_sha256=cost,snapshots_sha256=states,
        train_floors=sorted(floors),seconds=row["duration"]))


def score_release(scope,permit,identity):
    seal_path=scope/"stage1-seal.json"
    seal=signed(seal_path,permit["stage1_seal_sha256"])
    if seal["freeze_sha256"]!=identity or len(seal["cells"])!=510:
        raise PermissionError("scoring is not authorized for this sealed matrix")
    roster=signed(permit["roster_path"],permit["roster_sha256"])
    if (roster["schema"]!="alfworld-v5-terminal-roster-v1"
            or set(roster["seeds"])!={str(s) for s in seal["seeds"]}):
        raise PermissionError("unrecognized release roster")
    tree=physical(roster["tree"],v5.V5/"sealed-scoring")
    excluded={floor for entry in seal["cells"] for floor in entry["train_floors"]}
    for slots in roster["seeds"].values():
        require_roster(slots,excluded)
    return seal,roster,tree


def require_roster(slots,excluded):
    if set(slots)!=set(DEFAULT_ORDER) or any(len(rows)!=TERMINAL_PER_SLOT for rows in slots.values()):
        raise ValueError("scoring roster requires five scenes in every slot")
    games=set()
    ids=set()
    for entries in slots.values():
        for row in entries:
            parts=Path(row["game"]).parts
            if (len(parts)!=3 or parts[-1]!="game.tw-pddl" or any(x in ("/","..") for x in parts)
                    or not sha(row["sha256"]) or not isinstance(row["episode_id"],str) or not row["episode_id"]):
                raise PermissionError("wrong terminal scene schema")
            floor=int(parts[0].rsplit("-",1)[-1])
            if floor!=row["floor"] or floor in excluded or row["game"] in games or row["episode_id"] in ids:
                raise PermissionError("non-independent terminal scene")
            games.add(row["game"])
            ids.add(row["episode_id"])


@contextmanager
def released_episode(path,ledger,game,horizon):
    with native_file(path,ledger,game,"final_test","reuse",horizon) as adapter:
        yield adapter

def score_one(scope,index,key,seal,roster,tree):
    v5.cpu(key[0])
    scratch=scope/"score"/f"{index:03d}"
    scratch.mkdir(exist_ok=False)
    train=scope/"train"/f"{index:03d}"
    entry=seal["cells"][index]
    receipt=read_seal(train/"cell-seal.json",entry["cell_sha256"])
    assert receipt["key"]==list(key)
    cost=read_seal(train/"cost.json",receipt["cost_sha256"])
    snapshots=read_seal(train/"snapshots.json",receipt["snapshots_sha256"])
    cases=roster["seeds"][str(key[0])]
    write_seal(scratch/"final-evaluation-started.json",dict(key=list(key),stage1_sha256=entry["cell_sha256"]))
    runtime_imports(scratch)
    import os,tempfile
    os.environ.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
    tempfile.tempdir=str(scratch)
    readonly=[v5.ROOT/"src",v5.ROOT/"experiments",v5.V5/".venv",NATIVE_RUNTIME,train,tree,
              *(Path(p) for p in ("/usr","/etc","/proc","/sys","/dev/urandom","/dev/random","/dev/shm"))]
    landlock(readonly,[scratch,Path("/dev/null"),Path("/dev/shm")])
    store=SnapshotStore(train/"weights")
    before=store.module_receipts(cost["module_sha256"])
    ledger=InteractionLedger(7200)
    final_slot=DEFAULT_ORDER[-1] if key[2]=="default" else DEFAULT_ORDER[0]
    online,terminal=[],[]
    start=monotonic()
    with deadline():
        for slot in DEFAULT_ORDER:
            for snapshot,answer in ((slot,online),(final_slot,terminal)):
                rules,actor,models=store.restore(key,snapshots[snapshot])
                for row in cases[slot]:
                    path=physical(tree/row["game"],tree)
                    if file_sha(path)!=row["sha256"]:
                        raise ValueError("released game hash mismatch")
                    def opener(ledger,game,kind,horizon):
                        return released_episode(path,ledger,game,horizon)
                    noise=Noise(key[0],row["episode_id"],key[4],key[5],key[3]=="closed_world")
                    solved,_,info=v5.episode(ledger,row["game"],rules,actor,models,noise,60,opener=opener)
                    answer.append(dict(slot_id=slot,episode_id=row["episode_id"],success=solved,steps=info["steps"]))
    result=stage2_body(cost,online,terminal,before,store.module_receipts(cost["module_sha256"]))
    if ledger.snapshot()["total"]!=result["scoring_physical_steps"]:
        raise ValueError("paired scoring ledger mismatch")
    write_seal(scratch/"pairs.json",result)
    write_seal(scratch/"scoring-time.json",dict(seconds=monotonic()-start))


def isolated(worker,args):
    with mp.get_context("spawn").Pool(1,maxtasksperchild=1) as child:
        child.starmap(worker,[args])


def aggregate(scope,phase,keys,freeze_sha):
    cells=[]
    seconds=0.
    for index,key in enumerate(keys):
        train=scope/"train"/f"{index:03d}"
        p=train/"cell-seal.json"
        receipt=v5.read(p)
        if receipt["key"]!=list(key):
            raise ValueError("aggregate matrix index mismatch")
        cost_path=train/"cost.json"
        stage1=validate_stage1(read_seal(cost_path,receipt["cost_sha256"]))
        read_seal(train/"snapshots.json",receipt["snapshots_sha256"])
        seconds+=receipt["seconds"]
        if phase=="train":
            cells.append(dict(cell_sha256=file_sha(p),train_floors=receipt["train_floors"]))
        else:
            score=scope/"score"/f"{index:03d}"
            paired=score/"pairs.json"
            validate_stage2(stage1,v5.read(paired))
            seconds+=v5.read(score/"scoring-time.json")["seconds"]
            cells.append(dict(stage1=str(cost_path),stage1_sha256=receipt["cost_sha256"],stage2=str(paired),
                              stage2_sha256=file_sha(paired)))
    if seconds>WALL_MATRIX:
        raise RuntimeError("cumulative cell wall budget exhausted")
    out=dict(freeze_sha256=freeze_sha,seconds=seconds,cells=cells,seeds=sorted({key[0] for key in keys}))
    stage=1 if phase=="train" else 2
    s1=scope/"s1/summary.json"
    if stage==2 and s1.is_file():
        out["s1_sha256"]=file_sha(s1)
    print(write_seal(scope/f"stage{stage}-seal.json",out),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=("prepare","train","seal-train","score","seal-score","s1"),required=True)
    parser.add_argument("--freeze-sha",required=True)
    parser.add_argument("--permit",type=Path,required=True)
    parser.add_argument("--permit-sha",required=True)
    parser.add_argument("--shard-index",type=int)
    args=parser.parse_args()
    v5.cpu()
    freeze,permit,cfg,keys=authority(args)
    scope=physical(EXEC/args.freeze_sha,EXEC)
    scope.mkdir(parents=True,exist_ok=True)
    if args.stage=="prepare":
        return prepare(scope,cfg["seeds"])
    if args.stage=="s1":
        from experiments.alfworld_kecrl_v5_skill_s1 import run
        return run(scope/"s1",SHARDS,all_seeds=True)
    if args.stage=="seal-train":
        return aggregate(scope,"train",keys,args.freeze_sha)
    if args.stage in {"score","seal-score"}:
        seal,roster,tree=score_release(scope,permit,args.freeze_sha)
        if args.stage=="seal-score":
            return aggregate(scope,"score",keys,args.freeze_sha)
    if args.shard_index is None or not 0<=args.shard_index<SHARDS:
        raise ValueError("a unique static shard index from 0 to 19 is required")
    selected=list(enumerate(keys))[args.shard_index::SHARDS]
    if args.stage=="train":
        bundles=train_bundles(scope,{k[0] for _,k in selected},freeze)
        (scope/"train").mkdir(exist_ok=True)
        for index,key in selected:
            isolated(train_one,(scope,index,key,cfg,bundles[key[0]]))
    else:
        (scope/"score").mkdir(exist_ok=True)
        for index,key in selected:
            isolated(score_one,(scope,index,key,seal,roster,tree))


if __name__=="__main__":
    main()
