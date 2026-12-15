"""中央桥接 v1 冻结输入、布局和预算契约。"""
from __future__ import annotations

from collections import Counter
from itertools import product
from pathlib import Path
import json
import os
import random
import time

from experiments import crafter_knowledge_skill_bridge_v1_protocol as base

ROOT, NAME = base.ROOT, base.NAME
SCIENCE = ROOT/f"configs/{NAME}_formal_science_v1.json"
AUTH = ROOT/f"configs/{NAME}_formal_authorization_v1.json"
SCIENTIFIC_SHA = "98e1e377c3b0ec1ce0d7afe643611a6acb6a7afe02993ca36bf5846b49df1181"
AUTH_SHA = "5428cab59fca70a5df07247104c22172d48da3d3c4f6cea731aa653f6534e51b"
BINDING=ROOT/f"configs/{NAME}_formal_execution_v1.json"
OUTPUT=ROOT/"results"/base.SLUG/"formal-v1"
LOG=ROOT/"logs"/base.SLUG/"formal-v1"
WEIGHTS=ROOT/"checkpoints"/base.SLUG/"formal-v1"
ARMS=("A","B","C","D")
ROOTS=tuple(range(2026120701,2026120713))
SLOTS=("wood_open","forge_wood","stone_near","stone_far","wood_refill","forge_stone")
GOALS=("wood","wood_pickaxe","stone","stone_pickaxe","chain")
ACTION=base.ACTIONS+("make_wood_pickaxe","make_stone_pickaxe")
DIRS=base.DIRS
CAPS={"development":864,"qualification":3456,"composition":576,"retention":192}
COUNTS={"development":72,"qualification":288,"composition":24,"retention":16}
KERNEL=dict(adaptation_updates=48, prior_updates=64, adam_lr=.02, architecture="relative_rgb_onehot_68_tanh64_7",
            endpoint="fixed_single_endpoint_per_SPI", source_inner_updates=0, precision="FP32")


def pin(path):
    p=Path(path).resolve(strict=True)
    return dict(path=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                sha256=base.digest(p.read_bytes()))


def read(p, digest=None):
    if digest is not None:
        return json.loads(base.load_bytes(p,digest))
    return json.loads(p.read_text())


def freeze():
    s=read(SCIENCE,SCIENTIFIC_SHA)
    auth=read(AUTH,AUTH_SHA)
    assert auth["science"]==pin(SCIENCE) and auth["hardware"]==s["runtime"]
    for field in ("signed_decision","central_verified_preflight"):
        base.load_pin(s[field])
    assert tuple(row["root_seed"] for row in s["roots"])==ROOTS
    assert tuple(row["arm"] for row in s["arms"])==ARMS
    assert s["project_caps"]==dict(env_steps=244224,parameter_updates=18432,episodes=19200,
                                    primary_wall_seconds=43200,independent_CPU_audit_wall_seconds=1800)
    assert s["per_root_arm_caps"]["total"]==dict(trials=400,env_steps=5088,parameter_updates=384,
                                               construct=400,reset=400,rebuild=400,wall_seconds=900)
    return s


def knowledge(science):
    seal_path=ROOT/science["knowledge_seal"]["path"]
    seal=read(seal_path,science["knowledge_seal"]["sha256"])
    out={}
    for record in science["roots"]:
        key=record["historical_root"]
        ref=seal["roots"][key]
        assert ref["status"]=="sealed" and ref["receipt_sha256"]==record["receipt_sha256"]
        folder=seal_path.parent/"knowledge"/key
        receipt=read(folder/"receipt.json",record["receipt_sha256"])
        assert receipt["artifact_index_sha256"]==record["index_sha256"] and receipt["root_seed"]==int(key)
        index=read(folder/"index.json",record["index_sha256"])
        assert index["primary.json"]==record["primary_sha256"]
        primary=read(folder/"primary.json",record["primary_sha256"])
        assert primary["knowledge_frozen"] is True and primary["root_seed"]==int(key)
        views={"A":[]}
        for name, entry in record["views"].items():
            view=primary["views"][entry["view"]]
            projection=[r for r in view if r["mechanism"]["target"]["item"] in ("wood_pickaxe","stone_pickaxe")]
            assert base.digest(base.canonical(projection))==entry["selected_projection_sha256"]
            wood=next(r["mechanism"] for r in projection if r["mechanism"]["target"]["item"]=="wood_pickaxe")
            assert wood["id"]==entry["wood_pickaxe_rule"]
            assert any(x.get("item")=="wood" and x["threshold"]==entry["wood_threshold"] for x in wood["p_start"])
            if name=="C_D":
                assert wood["cognitive_status"]=="confirmed"
                assert any(r["mechanism"]["id"]=="public_wood_sword_wood1_stone0" and
                           r["mechanism"]["cognitive_status"]=="confirmed" for r in view)
                views.update(C=projection,D=projection)
            else:
                views[name]=projection
        assert views["B"][0]==views["C"][0]
        out[record["root_seed"]]=views
    return out


def by_item(view):
    return {r["mechanism"]["target"]["item"]:r["mechanism"] for r in view}


def holds(rule,inventory,table):
    for p in rule:
        if p["name"]=="nearby" and p["object"]=="table":
            if not table:
                return False
        elif p["name"]=="inventory_at_least":
            if inventory.get(p["item"],0)<p["threshold"]:
                return False
        else:
            raise ValueError("未支持的知识条件")
    return True


def next_slot(view,inv,table):
    rules=by_item(view)
    def material_missing(item,resource):
        return next(p["threshold"] for p in rules[item]["p_start"] if p.get("item")==resource)>inv[resource]
    if not inv["wood_pickaxe"]:
        item="wood_pickaxe"
        return ("wood_open" if material_missing(item,"wood") else "forge_wood"),rules[item]
    item="stone_pickaxe"
    if material_missing(item,"stone"):
        return "stone_far",rules[item]
    if material_missing(item,"wood"):
        return "wood_refill",rules[item]
    return "forge_stone",rules[item]


def demand_schedule(view):
    initial=dict(wood=1,stone=0,wood_pickaxe=0,stone_pickaxe=0,health=9)
    first,_=next_slot(view,initial,True)
    other="wood_open" if first=="forge_wood" else "forge_wood"
    return (first,other,*SLOTS[2:])


def goal_for(slot):
    return dict(wood_open="wood", wood_refill="wood", stone_near="stone", stone_far="stone",
                forge_wood="wood_pickaxe",forge_stone="stone_pickaxe")[slot]


def rotate(x,y,k):
    return ((x,y),(-y,x),(-x,-y),(y,-x))[k]


def scene_shape(row):
    return min(tuple(sorted(((y if swap else x)*sx,(x if swap else y)*sy,m)
                            for x,y,m in row["tiles"]))
               for swap,sx,sy in product((False,True),(-1,1),(-1,1)))


def make_scene(rng,root,role,slot,number,used):
    rotation=number%4
    facing=(number//4)%4
    if role=="composition":
        # A 1-wood witness at the table; the far field has the two raw materials.
        # The cross-material half starts empty and moves the ore off the spawn ray.
        kind="witness" if number<12 else "cross"
        points=[(0,-1,"table"),(3,0,"stone"),(3,1,"tree"),(2,-1,"tree")]
        if kind=="cross":
            points=[(0,-1,"table"),(3,1,"stone"),(2,1,"tree"),(3,-1,"tree")]
        inv=[int(kind=="witness"),0,0,0]
    else:
        kind=slot
        points=[(0,-1,"table"),(2,0,"stone"),(2,1,"tree"),(1,0,"tree")]
        inv={
           "wood_open":[0,0,0,0],"wood_refill":[1,0,1,0],"forge_wood":[2,0,0,0],
           "stone_near":[0,0,1,0],"stone_far":[1,0,1,0],"forge_stone":[1,1,1,0],
        }[slot]
        if slot in ("stone_near","stone_far"):
            points=[(0,-1,"table"),(1+number%2 if slot=="stone_near" else 3,0 if slot=="stone_near" else number//4%2,"stone"),
                    (2,1,"tree"),(1,-1,"tree")]
        if slot in ("wood_open","wood_refill"):
            x,y=((1,0),(2,-1),(3,1))[number//4%3]
            points=[(0,-1,"table"),(3,0,"stone"),(x,y,"tree"),(-3,1,"tree")]
            inv[0]=number//4%2
        if slot in ("forge_wood","forge_stone"):
            x,y=((0,-1),(-2,0),(-2,-1))[number//4%3]
            points=[(x,y,"table"),(3,0,"stone"),(2,1,"tree"),(1,-1,"tree")]
        if role=="retention":
            inv=[0,0,0,0]
    tiles=[(*rotate(x,y,rotation),m) for x,y,m in points]
    positions={(x,y) for x,y,_ in tiles}
    available=[(x,y) for x in range(-3,4) for y in range(-3,4) if (x,y)!=(0,0) and (x,y) not in positions]
    row=dict(root=root,role=role,slot=slot,number=number,facing=facing,kind=kind,
             start=inv,scene_id=f"{root}-{role}-{slot}-{number:02d}")
    while True:
        marks=[(x,y,"grass") for x,y in rng.sample(available,9)]
        row["tiles"]=[list(p) for p in sorted(tiles+marks)]
        identity=scene_shape(row)
        if identity not in used:
            break
    used.add(identity)
    row["seed"]=rng.randrange(1,2**31-1)
    return row


def build_layouts(roots=ROOTS):
    used=set()
    seen_seed=set()
    output={}
    for root in roots:
        rng=random.Random(root)
        output[str(root)]={}
        for role,n,slots in (("development",12,SLOTS),("qualification",48,SLOTS),
                             ("composition",24,("chain",)),("retention",8,("wood_open",))):
            rows=[]
            for slot in slots:
                for number in range(n):
                    row=make_scene(rng,root,role,slot,number,used)
                    while row["seed"] in seen_seed:
                        row["seed"]=rng.randrange(1,2**31-1)
                    seen_seed.add(row["seed"])
                    rows.append(row)
            output[str(root)][role]=rows
    return output


def role_rows(layouts,root,role,slot=None):
    rows=layouts[str(root)][role]
    assert all(r["root"]==root and r["role"]==role for r in rows)
    return rows if slot is None else [r for r in rows if r["slot"]==slot]


def check_layouts(layouts):
    shapes,seeds,ids=set(),set(),set()
    for root in ROOTS:
        for role in COUNTS:
            rows=role_rows(layouts,root,role)
            assert len(rows)==(8 if role=="retention" else COUNTS[role])
            for row in rows:
                sid,seed,shape=row["scene_id"],row["seed"],scene_shape(row)
                if sid in ids or seed in seeds or shape in shapes:
                    raise PermissionError("角色或根流的原生布局定义相交")
                seeds.add(seed)
                ids.add(sid)
                shapes.add(shape)
    return len(shapes)


class Ledger:
    """先收费，再交互；同一个账本也用于满额合成准入。"""
    def __init__(self,journal=None,clock=time.monotonic):
        self.counts=Counter()
        self.completed=Counter()
        self.journal=journal
        self.clock=clock
        self.started=clock()
        self.sequence=0

    def allow(self,role,kind,amount=1):
        if self.clock()-self.started>=900:
            raise base.BudgetError("根臂墙钟上限")
        limits={"step":CAPS.get(role,0),"trial":COUNTS.get(role,0),
                "construct":COUNTS.get(role,0),"reset":COUNTS.get(role,0),"rebuild":COUNTS.get(role,0)}
        if kind=="update":
            return sum(v for (_,k),v in self.counts.items() if k=="update")+amount<=384
        if kind=="invoke_replay":
            return role in ("composition","retention","qualification")
        return kind in limits and self.counts[role,kind]+amount<=limits[kind]

    def emit(self,event):
        if self.journal is not None:
            with self.journal.open("ab") as out:
                out.write(base.canonical(event)+b"\n")
                out.flush()

    def call(self,role,kind,scene,work=lambda:None,**details):
        if not self.allow(role,kind):
            raise base.BudgetError(f"{role}/{kind} 硬上限")
        self.sequence+=1
        seq=self.sequence
        self.counts[role,kind]+=1
        row=dict(seq=seq,role=role,kind=kind,scene=scene,**details)
        self.emit(dict(event="begin",**row))
        result=work()
        self.completed[role,kind]+=1
        self.emit(dict(event="finish",**row))
        return result

    def merge(self,receipt):
        for row in receipt["counts"]:
            role,kind,n=row["role"],row["kind"],row["attempted"]
            if not self.allow(role,kind,n):
                raise base.BudgetError("独立资格计费超过根臂预算")
            self.counts[role,kind]+=n
            self.completed[role,kind]+=row["completed"]

    def summary(self):
        return [dict(role=r,kind=k,attempted=n,completed=self.completed[r,k])
                for (r,k),n in sorted(self.counts.items())]


def atomic_json(path,value):
    """先持久化临时字节，再独占链接成正式回执，禁止覆盖。"""
    temp=path.with_suffix(path.suffix+".pending")
    sha=base.write_new(temp,value)
    os.link(temp,path)
    temp.unlink()
    return sha
