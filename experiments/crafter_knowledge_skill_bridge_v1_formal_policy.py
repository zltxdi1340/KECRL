"""公开 RGB Policy、可信 Crafter 安装端和有界执行。"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from io import BytesIO
import os

import numpy as np
from PIL import Image, ImageEnhance

from experiments import crafter_knowledge_skill_bridge_v1 as pre
from experiments import crafter_knowledge_skill_bridge_v1_formal_protocol as p

ITEMS=("wood","stone","wood_pickaxe","stone_pickaxe","health")
MATERIALS=("tree","stone","table","sand","grass","water")
FEATURES=68
CRAFT={"wood_pickaxe":5,"stone_pickaxe":6}
NATIVE={**{i:"collect_"+i for i in ("wood","stone")},**{i:"make_"+i for i in CRAFT}}


@dataclass(frozen=True)
class Public:
    rgb: np.ndarray
    inv: dict


def packet(rgb,inventory):
    if rgb.shape!=(64,64,3) or rgb.dtype!=np.uint8:
        raise ValueError("仅接收公开 RGB64")
    inv={key:int(inventory[key]) for key in ITEMS}
    if any(not 0<=v<=9 for v in inv.values()):
        raise ValueError("公开库存越界")
    return Public(rgb.copy(),inv)


class Ground:
    def __init__(self,assets):
        night, slope=[],[]
        for material in MATERIALS:
            with Image.open(assets/f"{material}.png") as img:
                rgb=img.convert("RGB").resize((7,7),Image.Resampling.NEAREST)
            bright=np.asarray(rgb,np.float32).reshape(-1)
            dark=(.5*np.asarray(ImageEnhance.Color(rgb).enhance(.4),np.float32)+[0.,8.,32.]).reshape(-1)
            night.append(dark)
            slope.append(bright-dark)
        self.night=np.asarray(night,dtype=np.float32)
        self.slope=np.asarray(slope,dtype=np.float32)
        self.norm=(self.slope**2).sum(axis=1)

    def grid(self,rgb):
        tiles=rgb[:49,:63].reshape(7,7,9,7,3).transpose(0,2,1,3,4).reshape(63,147).astype(np.float32)
        alphas=np.clip(((tiles+.5)@self.slope.T-(self.night*self.slope).sum(1))/self.norm,.5,1)
        predicted=(self.night[None]+alphas[...,None]*self.slope[None]).astype(np.int16)
        fits=(np.abs(predicted-tiles[:,None])<=1).all(axis=2)
        return {(i%9-4,i//9-3):MATERIALS[np.argmax(mask)] for i,mask in enumerate(fits) if mask.sum()==1}


def near_table(grid):
    return any(m=="table" and max(abs(x),abs(y))<=1 for (x,y),m in grid.items())


def nearest(grid,item):
    loc=[(x,y) for (x,y),m in grid.items() if m==item]
    return min(loc,key=lambda pos:(abs(pos[0])+abs(pos[1]),pos)) if loc else None


def features(obs,grid,goal,heading):
    vals=[]
    for item in MATERIALS[:3]:
        pos=nearest(grid,item)
        vals.extend(float(pos is not None and pos[i]==d) for i in (0,1) for d in range(-4,5))
    vals.extend(obs.inv[k]/3 for k in ITEMS[:4])
    vals.extend(float(g==goal) for g in p.GOALS)
    vals.extend(float(d==heading) for d in range(-1,4))
    return vals


def reference_goal(obs):
    inv=obs.inv
    if not inv["wood_pickaxe"]:
        return "wood_pickaxe" if inv["wood"] else "wood"
    if not inv["stone"]:
        return "stone"
    return "stone_pickaxe" if inv["wood"] else "wood"


def teacher(obs,grid,goal,heading):
    target=reference_goal(obs) if goal=="chain" else goal
    material={"wood":"tree","stone":"stone","wood_pickaxe":"table","stone_pickaxe":"table"}[target]
    candidates={pos for pos,m in grid.items() if m==material}
    def adjacent(pos):
        x,y=pos
        if target in CRAFT:
            return CRAFT[target] if any(max(abs(x-a),abs(y-b))<=1 for a,b in candidates) else None
        for i,(dx,dy) in enumerate(p.DIRS):
            if (x+dx,y+dy) in candidates:
                return 4 if heading==i else i
        return None
    queue=deque([((0,0),None)])
    visited={(0,0)}
    while queue:
        (x,y),initial=queue.popleft()
        action=adjacent((x,y))
        if action is not None:
            return action if initial is None else initial
        for direction,(dx,dy) in enumerate(p.DIRS):
            dest=x+dx,y+dy
            if dest not in visited and grid.get(dest) in ("sand","grass"):
                visited.add(dest)
                queue.append((dest,direction if initial is None else initial))
    return None


def new_model(device):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(FEATURES,64),torch.nn.Tanh(),torch.nn.Linear(64,len(p.ACTION))).to(device)


def initialize(seed,device,prior=None):
    import torch
    torch.manual_seed(seed)
    model=new_model(device)
    if prior is not None:
        model.load_state_dict(prior.state_dict())
    return model


def fit(model,examples,updates,ledger,device,identity):
    import torch
    if not examples:
        return False
    x=torch.tensor([v for v,_ in examples],dtype=torch.float32,device=device)
    y=torch.tensor([a for _,a in examples],dtype=torch.long,device=device)
    opt=torch.optim.Adam(model.parameters(),lr=p.KERNEL["adam_lr"],fused=False)

    def update():
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(x),y)
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            raise RuntimeError("参数更新出现非有限损失")
    for _ in range(updates):
        ledger.call("development","update",identity,update)
    return True


def weight(model,path):
    import torch
    with path.open("xb") as output:
        torch.save({key:value.detach().cpu() for key,value in model.state_dict().items()},output)
        output.flush()
        os.fsync(output.fileno())
    return p.pin(path)


def load_model(pin,device):
    import torch
    model=new_model(device)
    model.load_state_dict(torch.load(BytesIO(p.base.load_pin(pin)),map_location="cpu",weights_only=True),strict=True)
    return model.eval().requires_grad_(False)


class Actor:
    def __init__(self,model,device):
        self.model,self.device=model.eval(),device

    def __call__(self,vector):
        import torch
        with torch.inference_mode():
            scores=self.model(torch.tensor(vector,dtype=torch.float32,device=self.device)).cpu().numpy()
        if not np.isfinite(scores).all():
            raise ValueError("非有限动作分数")
        ordered=np.sort(scores)
        return int(scores.argmax()),float(ordered[-1]-ordered[-2])


class Native:
    def __init__(self,row,role,ledger,limit):
        import crafter
        from crafter import objects
        self.sid=row["scene_id"]
        self.env=ledger.call(role,"construct",self.sid,lambda:pre.measured_world_reset(
            lambda:crafter.Env(area=(11,11),seed=row["seed"],reward=False,length=limit))[0],
            internal_world_resets=1)
        ledger.call(role,"reset",self.sid,lambda:pre.measured_world_reset(self.env.reset),internal_world_resets=1)
        def install():
            world=self.env._world
            world.reset(seed=row["seed"])
            for x in range(11):
                for y in range(11):
                    world[x,y]="sand" if 0<x<10 and 0<y<10 else "water"
            for x,y,m in row["tiles"]:
                world[x+5,y+5]=m
            player=objects.Player(world,(5,5))
            player.facing=p.DIRS[row["facing"]]
            player.inventory.update(zip(ITEMS[:4],row["start"],strict=True))
            world.add(player)
            self.env._player,self.env._last_health=player,player.health
            self.env._update_time()
            return packet(self.env.render(),player.inventory)
        self.public=ledger.call(role,"rebuild",self.sid,lambda:pre.measured_world_reset(install)[0],
                                internal_world_resets=1)
        self.ids=tuple(self.env.action_names.index(a) for a in p.ACTION)

    def step(self,index):
        rgb,_,done,info=self.env.step(self.ids[index])
        self.public=packet(rgb,info["inventory"])
        achievements={item:int(info["achievements"][name]) for item,name in NATIVE.items()}
        return self.public,achievements,bool(done)


class Virtual:
    """同一公开 RGB 几何的合成物理，仅开发校准及合成测试。"""
    def __init__(self,row,role,ledger,limit,ground):
        self.cells={(x,y):"sand" for x,y in product_range()}
        self.cells.update({(x,y):m for x,y,m in row["tiles"]})
        self.pos=(0,0)
        self.heading=row["facing"]
        self.stock=dict(zip(ITEMS,(*row["start"],9),strict=True))
        self.progress=dict.fromkeys(NATIVE,0)
        self.ground=ground
        self.limit=limit
        self.ticks=0
        for op in ("construct","reset","rebuild"):
            ledger.call(role,op,row["scene_id"])
        self.public=self.render()

    def render(self):
        grid=np.zeros((64,64,3),np.uint8)
        tex=(self.ground.night+.8*self.ground.slope).astype(np.uint8).reshape(-1,7,7,3)
        for y in range(-3,4):
            for x in range(-4,5):
                material=self.cells.get((self.pos[0]+x,self.pos[1]+y),"water")
                i,j=(3+y)*7,(4+x)*7
                grid[i:i+7,j:j+7]=tex[MATERIALS.index(material)]
        grid[21:28,28:35]=self.heading*20
        return Public(grid,dict(self.stock))

    def step(self,index):
        self.ticks+=1
        if index<4:
            self.heading=index
        dx,dy=p.DIRS[self.heading]
        ahead=self.pos[0]+dx,self.pos[1]+dy
        material=self.cells.get(ahead)
        goal=None
        if index<4 and material in ("sand","grass"):
            self.pos=ahead
        elif index==4:
            if material=="tree":
                goal="wood"
            if material=="stone" and self.stock["wood_pickaxe"]:
                goal="stone"
            if goal:
                self.cells[ahead]="grass" if goal=="wood" else "sand"
        elif index in (5,6):
            table=any(m=="table" and max(abs(x-self.pos[0]),abs(y-self.pos[1]))<=1 for (x,y),m in self.cells.items())
            if table and self.stock["wood"] and (index==5 or self.stock["stone"]):
                goal="wood_pickaxe" if index==5 else "stone_pickaxe"
                self.stock["wood"]-=1
                self.stock["stone"]-=index==6
        if goal:
            self.stock[goal]+=1
            self.progress[goal]+=1
        self.public=self.render()
        return self.public,dict(self.progress),self.ticks>=self.limit


def product_range():
    return ((x,y) for x in range(-4,5) for y in range(-4,5))


def apply_step(world,ledger,role,sid,action,goal,obs,grid,rule,trace,policy,margin,vector):
    if type(action) is not int or action not in range(len(p.ACTION)) or not allowed_action(action,goal):
        return None,"action_contract"
    if action in (5,6):
        if obs.inv["wood"]<1 or (action==6 and obs.inv["stone"]<1) or not near_table(grid):
            return None,"craft_start_contract"
        if rule and (not p.holds(rule["p_start"],obs.inv,True) or not p.holds(rule["p_hold"],obs.inv,True)):
            return None,"knowledge_start_hold_contract"
    if action==4 and goal=="stone" and not obs.inv["wood_pickaxe"]:
        return None,"stone_start_contract"
    after,ach,done=ledger.call(role,"step",sid,lambda:world.step(action),action=action)
    trace.append(dict(action=action,goal=goal,before=obs.inv,after=after.inv,feature=vector,policy=policy,
                      margin=margin,native=ach,done=done))
    if after.inv["health"]!=9:
        return (after,ach,done),"health_hold_contract"
    return (after,ach,done),None


def allowed_action(action,goal):
    if goal=="chain":
        return True
    if goal in ("wood","stone"):
        return action<=4
    return action<4 or action==CRAFT[goal]


def reached(goal,initial,obs,ach):
    item="stone_pickaxe" if goal=="chain" else goal
    public=obs.inv[item]>initial[item]
    if public!=(ach[item]>0):
        return "unknown"
    return "success" if public else None


def stage_episode(row,role,goal,ground,ledger,factory,actor=None,policy=None,capture=None):
    sid=row["scene_id"]
    ledger.call(role,"trial",sid)
    env=factory(row,role,ledger,12)
    obs=env.public
    initial=dict(obs.inv)
    trace, examples=[],[]
    heading=-1
    status="failure"
    if capture is not None:
        capture.append(obs.rgb)
    public_initial=p.base.digest(obs.rgb.tobytes())
    if obs.inv["health"]!=9 or (goal=="stone" and not obs.inv["wood_pickaxe"]):
        return dict(status="unknown",steps=0,trace=[],initial_rgb_sha256=public_initial),[]
    for _ in range(12):
        grid=ground.grid(obs.rgb)
        vector=features(obs,grid,goal,heading)
        if actor is None:
            action,margin=teacher(obs,grid,goal,heading),None
            if action is None:
                status="unknown"
                break
            examples.append((vector,action))
        else:
            action,margin=actor(vector)
        response,veto=apply_step(env,ledger,role,sid,action,goal,obs,grid,None,trace,policy,margin,vector)
        if response is not None:
            obs,ach,done=response
            if capture is not None:
                capture.append(obs.rgb)
        if veto:
            status="contract_violation"
            break
        heading=action if action<4 else heading
        verdict=reached(goal,initial,obs,ach)
        if verdict or done:
            status=verdict or "failure"
            break
    return dict(status=status,steps=len(trace),trace=trace,initial_rgb_sha256=public_initial),examples
