"""Prebind v5 development acquisition floors using only public native feedback."""
from collections import defaultdict
from hashlib import sha256
import multiprocessing as mp

from experiments.alfworld_kecrl_v5 import ROOT, SEED0, input_bundle, read, write
from experiments.alfworld_kecrl_v5_env import TRAIN, floor_of, local_train, native, sandbox
from experiments.alfworld_kecrl_v4_control import atom, category
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger, Truth

PREPARED = ROOT / "logs/alfworld-kecrl-v5/recheck-public-acquisition/inputs.json"
CONTROL = frozenset(("drawer", "cabinet"))
SURFACE_FLOORS = (3, 28, 209, 214, 221, 229, 309, 310, 311, 312, 317, 322, 326, 328, 329, 330)
CLOSED_FLOORS = (1, 2, 4, 7, 8, 15, 16, 23, 208, 213, 224, 306, 313, 319)


def public_locations(obs):
    return sorted(a.args[0] for a, _ in obs.facts if a.name == "At")


def make_recipe(game, scope, ledger):
    with native(ledger, game, "probe") as ep:
        initial = ep.reset("public-v5-acquisition")
        locations = public_locations(initial)
        controlled = sorted(r for r in locations if category(r) in CONTROL)
        fixed = sorted(r for r in locations if category(r) == "sidetable")
        if not controlled or scope == "sidetable" and not fixed:
            return None
        source_order = sorted(locations, key=lambda r: (category(r) in CONTROL, r))
        prefix = []
        for r in source_order[:28]:
            current = ep.step(f"go to {r}")
            prefix.append(f"go to {r}")
            obs = current.observation
            if ep._detector.instances.get(r) == "openable_container" and obs.detect(atom("Open", r)) is Truth.FALSE:
                current = ep.step(f"open {r}")
                prefix.append(f"open {r}")
                obs = current.observation
            contents = sorted(a.args[0] for a, value in obs.facts if a.name == "In" and a.args[1] == r
                              and value is Truth.TRUE and a.args[0] not in locations
                              and not category(a.args[0]).endswith("lamp"))
            for obj in contents[:3]:
                take = f"take {obj} from {r}"
                got = ep.step(take)
                prefix.append(take)
                if got.terminated:
                    return None
                if got.observation.detect(atom("Holding", obj)) is Truth.TRUE:
                    held_prefix = [*prefix]
                    for candidate in controlled[:4]:
                        approached = ep.step(f"go to {candidate}")
                        held_prefix.append(f"go to {candidate}")
                        if ep._detector.instances.get(candidate) == "openable_container":
                            return dict(game=game, sha256=sha256(local_train(game).read_bytes()).hexdigest(),
                                        scope=scope, prefix=held_prefix, object_id=obj, action="move",
                                        control=candidate, surface=fixed[0] if scope=="sidetable" else candidate)
                    return None
            if current.terminated or current.truncated or len(prefix)>42:
                break
    return None


def inspect(job):
    scope, floor, games, scratch = job
    sandbox(scratch)
    ledger=InteractionLedger(400)
    from experiments.alfworld_kecrl_v5 import branch
    from experiments.alfworld_kecrl_v5_env import Noise
    for game in games:
        row=make_recipe(game,scope,ledger)
        if not row:
            continue
        control=branch(ledger,row,True,Noise(SEED0,"clean"))
        contrast=branch(ledger,row,False,Noise(SEED0,"clean"))
        if control is True and contrast is (scope=="sidetable"):
            print(scope,floor,"validated",flush=True)
            return dict(scope=scope,floor=floor,recipe=row,search_steps=ledger.total)
    return dict(scope=scope,floor=floor,recipe=None,search_steps=ledger.total)


def load(seed, bundle):
    prepared, ordinary, interventions=bundle
    data=read(PREPARED)
    if data["seed"] != SEED0:
        raise PermissionError("unexpected public acquisition prebinding")
    forbidden={floor_of(r["game"]) for slot in prepared["plan"].values() for rows in slot.values() for r in rows}
    forbidden.update(floor_of(r["game"]) for r in ordinary.values())
    forbidden.update(floor_of(r["game"]) for rows in interventions.values() for r in rows)
    seen=set()
    result=defaultdict(list)
    for item in data["floors"]:
        row=item["recipe"]
        if row is None:
            continue
        floor=floor_of(row["game"])
        if floor in forbidden or floor in seen:
            continue
        if sha256(local_train(row["game"]).read_bytes()).hexdigest()!=row["sha256"]:
            raise PermissionError("acquisition input changed")
        seen.add(floor)
        result[item["scope"]].append(row)
    return {**result, "public_preparation_steps":sum(item["search_steps"] for item in data["floors"])}


def main():
    from experiments.alfworld_kecrl_v5 import cpu
    cpu(SEED0)
    bundle=input_bundle(SEED0)
    occupied={floor_of(r["game"]) for slot in bundle[0]["plan"].values() for rows in slot.values() for r in rows}
    occupied.update(floor_of(r["game"]) for r in bundle[1].values())
    occupied.update(floor_of(r["game"]) for rows in bundle[2].values() for r in rows)
    jobs=[]
    for scope, floors in (("sidetable",SURFACE_FLOORS),("closed_container",CLOSED_FLOORS)):
        for floor in floors:
            if floor in occupied:
                continue
            paths=(p for p in TRAIN.glob(f"*-{floor}/*/game.tw-pddl"))
            candidates=sorted((str(p.relative_to(TRAIN.parent)) for p in paths),
                              key=lambda p: ("-SideTable-" not in p if scope=="sidetable" else "-Cabinet-" not in p,
                                             sha256(f"{SEED0}:{p}".encode()).digest()))
            if candidates:
                jobs.append((scope,floor,candidates[:4],PREPARED.parent/f"worker-{floor:03d}"))
    PREPARED.parent.mkdir(parents=True,exist_ok=False)
    with mp.get_context("spawn").Pool(20,maxtasksperchild=1) as pool:
        rows=pool.map(inspect,jobs)
    write(PREPARED,dict(seed=SEED0,floors=rows))


if __name__=="__main__":
    main()
