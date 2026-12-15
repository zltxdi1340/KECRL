"""批准的单技能 Crafter 开发预检。固定末点训练、独立资格与调用。"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
from importlib import metadata, util
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image, ImageEnhance

from experiments import crafter_knowledge_skill_bridge_v1_protocol as spec

RESULTS = spec.ROOT / "results" / spec.SLUG
LOGS = spec.ROOT / "logs" / spec.SLUG
CHECKPOINT = spec.ROOT / "checkpoints" / spec.SLUG / "train" / "policy.pt"
MIN_VALID = 48
THRESHOLD = .8
Z95 = 1.959963984540054
STAGES = ("train", "qualification", "register", "invocation")
COUNTS = {"train":384, "qualification":384, "invocation":32}


@dataclass(frozen=True)
class Public:
    rgb: np.ndarray
    wood: int
    health: int


def project_public(rgb, inventory):
    if not isinstance(rgb,np.ndarray) or rgb.shape!=(64,64,3) or rgb.dtype!=np.uint8:
        raise ValueError("公开 RGB64 规格不符")
    wood, health = inventory["wood"], inventory["health"]
    if type(wood) is not int or type(health) is not int or not (0<=wood<=9 and 0<=health<=9):
        raise ValueError("公开库存不可判定")
    return Public(rgb.copy(),wood,health)


class PublicTree:
    """从公开 7×7 瓦片拟合树的亮/暗端点，只输出相对射线证据。"""
    def __init__(self, path):
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((7,7),Image.Resampling.NEAREST)
        daylight = np.asarray(rgb,dtype=np.float64)
        self.night = .5*np.asarray(ImageEnhance.Color(rgb).enhance(.4),dtype=np.float64)+[0.,8.,32.]
        self.slope = daylight-self.night
        self.norm = float(np.sum(self.slope**2))

    def matches(self, tile):
        alpha = float(np.sum(self.slope*(tile.astype(np.float64)+.5-self.night))/self.norm)
        if not .5<=alpha<=1.005:
            return False
        reconstructed = (self.night + min(alpha,1.)*self.slope).astype(np.uint8)
        return bool(np.max(np.abs(reconstructed.astype(np.int16)-tile.astype(np.int16)))<=1)

    def rays(self, public):
        matches=[]
        for direction,(dx,dy) in enumerate(spec.DIRS):
            for distance in (1,2,3):
                x,y=(4+dx*distance)*7,(3+dy*distance)*7
                if self.matches(public.rgb[y:y+7,x:x+7]):
                    matches.append((direction,distance))
        return matches

    def feature(self, public, previous):
        vector = [0.]*18
        for d,n in self.rays(public):
            vector[3*d+n-1]=1.
        vector[12+previous]=1.
        return vector


def teacher(features):
    trees = [i for i,v in enumerate(features[:12]) if v==1.]
    if len(trees)!=1:
        raise ValueError("开发教师无唯一的公开树证据")
    direction, offset = divmod(trees[0],3)
    return 4 if offset==0 and features[12+direction] else direction


def make_model():
    import torch
    return torch.nn.Sequential(torch.nn.Linear(18,32),torch.nn.Tanh(),torch.nn.Linear(32,5))


class NeuralActor:
    def __init__(self, model, device):
        self.model,self.device=model.eval(),device

    def __call__(self, features):
        import torch
        with torch.inference_mode():
            vector=torch.tensor(features,dtype=torch.float32,device=self.device)
            logits=self.model(vector).cpu().numpy()
        if logits.shape!=(5,) or not np.isfinite(logits).all():
            raise ValueError("Policy 输出不可判定")
        return int(logits.argmax()),spec.digest(logits.tobytes())


def setup_torch(seed, device):
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if device=="cpu":
        return dict(device=device, threads=torch.get_num_threads(), precision="float32", deterministic=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=spec.UUID or torch.cuda.device_count()!=1:
        raise PermissionError("设备可见性与签发 UUID 不符")
    props=torch.cuda.get_device_properties(0)
    actual_uuid=str(props.uuid)
    if not actual_uuid.startswith("GPU-"):
        actual_uuid="GPU-"+actual_uuid
    if actual_uuid.lower()!=spec.UUID.lower():
        raise PermissionError("逻辑 cuda:0 映射到其他物理设备")
    torch.backends.cuda.matmul.allow_tf32=False
    return dict(device=device, physical_uuid=actual_uuid, name=props.name, precision="float32",
                threads=torch.get_num_threads(), deterministic=True, pid=os.getpid())


def train_model(examples,updates,lr,device,meter):
    import torch
    if not examples:
        raise ValueError("没有可训练的公开开发示范")
    model=make_model().to(device)
    x=torch.tensor([feature for feature,_ in examples],dtype=torch.float32,device=device)
    y=torch.tensor([action for _,action in examples],dtype=torch.long,device=device)
    opt=torch.optim.Adam(model.parameters(),lr=lr,fused=False)
    def update():
        opt.zero_grad(set_to_none=True)
        loss=torch.nn.functional.cross_entropy(model(x),y)
        loss.backward()
        opt.step()
        return float(loss.item())
    losses=[meter.call("update","development",update) for _ in range(updates)]
    if not all(np.isfinite(losses)):
        raise ValueError("训练损失不可判定")
    return model, losses


def measured_world_reset(work):
    from crafter import engine
    original=engine.World.reset
    count=0
    def reset(world,*a,**k):
        nonlocal count
        count+=1
        return original(world,*a,**k)
    engine.World.reset=reset
    try:
        value=work()
    finally:
        engine.World.reset=original
    if count!=1:
        raise RuntimeError("原生构造/reset/受控重建的 World.reset 次数变更")
    return value,count


class NativeRoom:
    """可信安装侧唯一持有布局。Policy 仅接收 Public 的数值投影。"""
    def __init__(self, row, meter):
        import crafter
        from crafter import objects

        sid=row["scene_id"]
        self.env=meter.call("construct",sid,lambda: measured_world_reset(
            lambda: crafter.Env(area=(9,9),size=(64,64),length=spec.CAP,reward=False,seed=row["seed"])),
            world_resets=True)
        self.action_ids=tuple(self.env.action_names.index(action) for action in spec.ACTIONS)
        meter.call("reset",sid,lambda:measured_world_reset(self.env.reset),world_resets=True)

        def install():
            world=self.env._world
            world.reset(seed=row["seed"])
            for x in range(9):
                for y in range(9):
                    world[x,y]="grass" if 0<x<8 and 0<y<8 else "stone"
            for x,y,material in spec.tagged_geometry(row):
                world[4+x,4+y]=material
            player=objects.Player(world,(4,4))
            player.facing=spec.DIRS[row["facing"]]
            world.add(player)
            self.env._player,self.env._last_health=player,player.health
            self.env._update_time()
            self.initial_achievement=player.achievements["collect_wood"]
            return project_public(self.env.render(),player.inventory)
        self.public=meter.call("controlled_rebuild",sid,lambda:measured_world_reset(install),world_resets=True)

    def step(self,action):
        rgb,_,done,info=self.env.step(self.action_ids[action])
        public=project_public(rgb,info["inventory"])
        delta=info["achievements"]["collect_wood"]-self.initial_achievement
        return public, bool(done), delta


def episode(room,ground,actor,meter,scene,*,assessment,library=None,capture=None):
    public=room.public
    if capture is not None:
        capture(public)
    first=spec.digest(public.rgb.tobytes())
    result=dict(scene_id=scene, initial_rgb_sha256=first,status="unknown",steps=0,trace=[])
    if public.wood!=0 or public.health!=9 or len(ground.rays(public))!=1:
        return dict(result,reason="invalid_or_unobservable_start")
    if library is not None:
        response=library.request_implementation(spec.transition_request())
        if response.status!="reused_module":
            return dict(result,reason="unavailable")
        result["module_id"]=response.module_id
    previous=5
    for _ in range(spec.CAP):
        features=ground.feature(public,previous)
        action, logits_sha=actor(features)
        if type(action) is not int or not 0<=action<len(spec.ACTIONS):
            return dict(result,status="contract_violation",reason="action_outside_contract")
        after,done,native_delta=meter.call("env_step",scene,lambda:room.step(action))
        if capture is not None:
            capture(after)
        result["steps"]+=1
        event=dict(features=features, action=action, logits_sha256=logits_sha,
                   public_wood=after.wood,public_health=after.health)
        if assessment:
            event["native_wood_achievement_delta"]=native_delta
        result["trace"].append(event)
        if after.health!=9 or not public.wood<=after.wood<=1:
            return dict(result,status="contract_violation",reason="hold_or_resource_violation")
        if assessment and (native_delta not in (0,1) or native_delta!=after.wood):
            return dict(result,reason="native_public_target_disagreement")
        if after.wood==1:
            return dict(result,status="success")
        if done:
            if result["steps"] != spec.CAP:
                return dict(result,reason="unexpected_native_stop")
            break
        previous,public=action,after
    return dict(result,status="failure",reason="finite_horizon")


def bridge_inputs(expected):
    config=json.loads(spec.load_bytes(spec.CONFIG,expected))
    if (config["name"]!=spec.NAME or config["roles"]!=spec.ROLES or config["episode_step_cap"]!=spec.CAP
            or config["qualification"]!={"min_valid":MIN_VALID,"threshold":THRESHOLD,"wilson_z":Z95}
            or config["history"]!={"path":spec.HISTORY,"sha256":spec.HISTORY_SHA}
            or config["historical_view_members"]!=[] or config["environment_steps"]!=COUNTS
            or config["gpu_uuid"]!=spec.UUID or config["stages"]!=list(STAGES)):
        raise PermissionError("桥接协议与许可边界不一致")
    for p in config["code"]+config["native_package"]:
        spec.load_pin(p)
    for package,version in config["packages"].items():
        if metadata.version(package)!=version:
            raise PermissionError(f"运行包版本改变：{package}")
    if sys.executable!=config["python"] or spec.digest(Path(sys.executable).read_bytes())!=config["python_sha256"]:
        raise PermissionError("绑定解释器改变")
    spec.load_pin(config["history"])
    return config


def permitted_layout(config,role):
    if role not in spec.ROLES:
        raise PermissionError("入口未获该角色读取权")
    rows=json.loads(spec.load_pin(config["layout_members"][role]))
    spec.check_layouts({role:rows})
    return rows


def validate_development(config):
    layouts={role:permitted_layout(config,role) for role in spec.ROLES}
    if layouts!=spec.make_layouts(config["layout_seed"]):
        raise PermissionError("布局与冻结生成规则不符")
    return spec.check_layouts(layouts)


def files_for_stage(config,stage):
    native = Path(util.find_spec("crafter").origin).parent
    reads=[spec.CONFIG, spec.ROOT/spec.HISTORY, LOGS/"launch.json"]
    reads += [spec.ROOT/p["path"] for p in config["code"]+config["native_package"]]
    reads.append(Path(config["tree_asset"]))
    if stage in spec.ROLES:
        reads.append(spec.ROOT/config["layout_members"][stage]["path"])
    if stage!="train":
        reads += [CHECKPOINT,RESULTS/"train"/"receipt.json"]
    if stage in {"register","invocation"}:
        reads.append(RESULTS/"qualification"/"receipt.json")
    if stage=="invocation":
        reads.append(RESULTS/"register"/"receipt.json")
    writes=[RESULTS/stage,LOGS/stage]
    if stage=="train":
        writes.append(CHECKPOINT.parent)
    return spec.FileBoundary(reads,writes,native_pkg=native)


def read_artifact(stage,sha):
    return json.loads(spec.load_bytes(RESULTS/stage/"receipt.json",sha))


def load_model(sha,device):
    import torch
    data=spec.load_bytes(CHECKPOINT,sha)
    model=make_model().to(device)
    model.load_state_dict(torch.load(BytesIO(data),weights_only=True,map_location="cpu"),strict=True)
    model.requires_grad_(False)
    return model.eval()


def actor_trials(rows, ground, actor, meter, *, seen, assessment, library=None):
    trials=[]
    for row in rows:
        captured=[]
        try:
            meter.call("trial",row["scene_id"],lambda:None)
            room=NativeRoom(row,meter)
            initial=spec.digest(room.public.rgb.tobytes())
            if initial in seen:
                trials.append(dict(scene_id=row["scene_id"],status="unknown",reason="initial_rgb_collision",
                                   initial_rgb_sha256=initial,steps=0,trace=[]))
                continue
            seen.add(initial)
            trial=episode(room,ground,actor,meter,row["scene_id"],assessment=assessment,
                          library=library,capture=captured.append)
        except spec.BudgetError as exc:
            trials.append(dict(scene_id=row["scene_id"],status="unknown",reason=str(exc),
                               steps=max(0,len(captured)-1),trace=[]))
            break
        folder=RESULTS/row["role"]/"public"
        folder.mkdir(exist_ok=True)
        path=folder/f"{row['scene_id']}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream,rgb=np.stack([p.rgb for p in captured]),
                               wood=np.array([p.wood for p in captured],dtype=np.int16),
                               health=np.array([p.health for p in captured],dtype=np.int16))
            stream.flush()
            os.fsync(stream.fileno())
        trial["public_archive"]=dict(file=path.name,sha256=spec.digest(path.read_bytes()))
        trials.append(trial)
    return trials


def parameter_id(model):
    return spec.digest(b"".join(v.detach().cpu().contiguous().numpy().tobytes() for v in model.state_dict().values()))


def trial_meter(stage,config):
    limit=spec.ROLES[stage]
    counts={kind:limit for kind in ("trial","construct","reset","controlled_rebuild")}
    counts["env_step"]=COUNTS[stage]
    if stage=="train":
        counts["update"]=config["updates"]
    else:
        counts["forward"]=COUNTS[stage]
    if stage=="invocation":
        counts["verification_forward"]=COUNTS[stage]
    return spec.Meter(counts,config["stage_wall_seconds"][stage],LOGS/stage/"physical.jsonl")


def train_stage(config,meter,ground,device):
    import torch

    trials=actor_trials(permitted_layout(config,"train"),ground,lambda v:(teacher(v),None),
                        meter,seen=set(),assessment=False)
    if len(trials)!=spec.ROLES["train"] or any(t["status"]!="success" for t in trials):
        raise RuntimeError("固定开发示范未齐备，候选未产生")
    examples=[(v["features"],v["action"]) for t in trials for v in t["trace"]]
    model,losses=train_model(examples,config["updates"],config["learning_rate"],device,meter)
    with CHECKPOINT.open("xb") as stream:
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},stream)
        stream.flush()
        os.fsync(stream.fileno())
    return dict(status="candidate_frozen", policy_sha256=spec.digest(CHECKPOINT.read_bytes()),
                architecture="linear18_tanh32_linear5",rule="unique_fixed_final_update",
                update_count=len(losses),first_loss=losses[0],last_loss=losses[-1],
                training_examples=len(examples),parameter_sha256=parameter_id(model),trials=trials)


def immutable_actor(model,device,meter):
    actor=NeuralActor(model,device)
    return lambda features:meter.call("forward","frozen_policy",lambda:actor(features))


def qualify_stage(config,meter,ground,device,train):
    sha=train["policy_sha256"]
    model=load_model(sha,device)
    before=parameter_id(model)
    if before!=train["parameter_sha256"]:
        raise PermissionError("独立进程加载的权重与唯一候选不同")
    seen={row["initial_rgb_sha256"] for row in train["trials"]}
    trials=actor_trials(permitted_layout(config,"qualification"),ground,immutable_actor(model,device,meter),
                        meter,seen=seen,assessment=True)
    gate=spec.qualification(trials,MIN_VALID,THRESHOLD,Z95)
    if before!=parameter_id(model) or spec.digest(CHECKPOINT.read_bytes())!=sha:
        raise PermissionError("资格期间候选参数或文件发生改变")
    return dict(status=gate["status"],assessment=gate,trials=trials,policy_sha256=sha,parameter_sha256=before,
                train_pid=train["pid"],qualification_role_sha256=config["layout_members"]["qualification"]["sha256"])


def register_stage(config,train,qualified,qualification_sha):
    if (qualified["pid"] in {train["pid"],os.getpid()} or qualified["train_pid"]!=train["pid"]
            or qualified["policy_sha256"]!=train["policy_sha256"]
            or qualified["parameter_sha256"]!=train["parameter_sha256"]
            or qualified["qualification_role_sha256"]!=config["layout_members"]["qualification"]["sha256"]):
        raise PermissionError("候选和独立资格来源不匹配")
    gate=spec.qualification(qualified["trials"],MIN_VALID,THRESHOLD,Z95)
    if gate!=qualified["assessment"] or qualified["status"]!=gate["status"]:
        raise PermissionError("资格决定不能由账本复算")
    entry=spec.library_entry(gate,train["policy_sha256"],qualification_sha,MIN_VALID,THRESHOLD)
    return dict(status="registered" if entry else "registration_denied",entry=entry,
                qualification_status=gate["status"],qualification_sha256=qualification_sha)


def read_public_trace(trial,ground):
    ref=trial["public_archive"]
    if ref["file"]!=f"{trial['scene_id']}.npz":
        raise PermissionError("公开档案的场景身份不符")
    data=spec.load_bytes(RESULTS/"invocation"/"public"/ref["file"],ref["sha256"])
    with np.load(BytesIO(data),allow_pickle=False) as trace:
        if set(trace.files)!={"rgb","wood","health"} or len(trace["rgb"])!=len(trial["trace"])+1:
            raise PermissionError("公开档案帧数或字段不符")
        obs=[project_public(frame,{"wood":int(wood),"health":int(health)})
             for frame,wood,health in zip(trace["rgb"],trace["wood"],trace["health"],strict=True)]
    if spec.digest(obs[0].rgb.tobytes())!=trial["initial_rgb_sha256"]:
        raise PermissionError("公开档案首帧不符")
    previous=5
    for before,after,event in zip(obs,obs[1:],trial["trace"]):
        features=ground.feature(before,previous)
        if features!=event["features"] or (after.wood,after.health)!=(event["public_wood"],event["public_health"]):
            raise PermissionError("公开 RGB 与实际 Policy 输入或输出观测不符")
        previous=event["action"]
        yield features


def verify_neural_trace(trials,actor,meter,ground=None):
    checked=0
    for row in trials:
        if not row["trace"]:
            continue
        vectors=read_public_trace(row,ground) if ground is not None else (e["features"] for e in row["trace"])
        for features,event in zip(vectors,row["trace"],strict=True):
            actual=meter.call("verification_forward",row["scene_id"],lambda:actor(features))
            if actual!=(event["action"],event["logits_sha256"]):
                raise PermissionError("注册调用动作或 logits 不能由封存网络独立复算")
            checked+=1
    return checked


def invocation_stage(config,meter,ground,device,train,qualified,registered,qualification_sha):
    expected=register_stage(config,train,qualified,qualification_sha)
    if registered["entry"]!=expected["entry"] or registered["status"]!="registered":
        raise PermissionError("Skill Library 注册条目未经独立资格")
    entry=registered["entry"]
    library=spec.restore_library(entry)
    old=train["policy_sha256"]
    model=load_model(old,device)
    before=parameter_id(model)
    seen={t["initial_rgb_sha256"] for t in train["trials"]+qualified["trials"]}
    trials=actor_trials(permitted_layout(config,"invocation"),ground,immutable_actor(model,device,meter),
                        meter,seen=seen,assessment=True,library=library)
    verified=verify_neural_trace(trials,NeuralActor(load_model(old,device),device),meter,ground)
    if before!=parameter_id(model) or before!=train["parameter_sha256"] or spec.digest(CHECKPOINT.read_bytes())!=old:
        raise PermissionError("调用使用了改变的权重")
    complete=(len(trials)==spec.ROLES["invocation"] and
              all(t["status"]=="success" and t.get("module_id")==entry["module_id"] for t in trials)
              and verified==meter.completed["env_step"]>0)
    return dict(status="verified_invocation" if complete else "invocation_not_verified",
                module_id=entry["module_id"], policy_sha256=old,parameter_sha256=before,trials=trials,
                independently_recomputed_actions=verified)


def worker(expected,stage,previous):
    config=bridge_inputs(expected)
    launch=json.loads((LOGS/"launch.json").read_text())
    if launch["pid"]!=os.getppid() or launch["protocol_sha256"]!=expected:
        raise PermissionError("独立 worker 缺少独占启动回执")
    correct_prefix=STAGES[:STAGES.index(stage)]
    if tuple(previous)!=correct_prefix:
        raise PermissionError("阶段前驱及顺序不符")
    environment="cpu" if stage=="register" else "cuda:0"
    if os.environ.get("CUDA_VISIBLE_DEVICES")!=("" if stage=="register" else spec.UUID):
        raise PermissionError("阶段设备或显存授权不符")
    folder=RESULTS/stage
    folder.mkdir(exist_ok=False)
    if stage=="train":
        CHECKPOINT.parent.mkdir(exist_ok=False)
    sys.addaudithook(files_for_stage(config,stage).hook)
    if stage!="train":
        train=read_artifact("train",previous["train"])
        if train["status"]!="candidate_frozen" or train["update_count"]!=config["updates"] or train["protocol_sha256"]!=expected:
            raise PermissionError("唯一训练末点无效")
    if stage in ("register","invocation"):
        qualified=read_artifact("qualification",previous["qualification"])
        if qualified["protocol_sha256"]!=expected:
            raise PermissionError("资格回执未绑定协议")
    if stage=="register":
        result=register_stage(config,train,qualified,previous["qualification"])
        device=dict(device="cpu", parameter_updates=0, pid=os.getpid())
    else:
        meter=trial_meter(stage,config)
        device=setup_torch(config["training_seed"],environment)
        spec.write_new(LOGS/stage/"device.json",device)
        ground=PublicTree(Path(config["tree_asset"]))
        if stage=="train":
            result=train_stage(config,meter,ground,environment)
        elif stage=="qualification":
            result=qualify_stage(config,meter,ground,environment,train)
        else:
            registered=read_artifact("register",previous["register"])
            result=invocation_stage(config,meter,ground,environment,train,qualified,registered,previous["qualification"])
        result["ledger"]=meter.summary()
    receipt=dict(result,stage=stage,protocol_sha256=expected,pid=os.getpid(),device=device)
    print(spec.write_new(folder/"receipt.json",receipt))


def gpu_snapshot():
    def query(dataset,fields):
        process=subprocess.run(["nvidia-smi","-i",spec.UUID,f"--query-{dataset}={fields}","--format=csv,noheader,nounits"],
                               text=True,capture_output=True,timeout=10,check=True)
        return [line for line in process.stdout.splitlines() if line.strip()]
    rows=query("gpu","index,uuid,memory.used,utilization.gpu")
    if len(rows)!=1:
        raise RuntimeError("GPU0 设备查询未唯一定位")
    index,uuid,memory,utilization=(field.strip() for field in rows[0].split(","))
    jobs=query("compute-apps","pid,gpu_uuid")
    snapshot=dict(index=int(index),uuid=uuid,memory_mib=int(memory),utilization_pct=int(utilization),
                  compute_processes=jobs,utc=datetime.now(timezone.utc).isoformat())
    snapshot["admitted"]=(snapshot["index"]==0 and uuid==spec.UUID and not jobs and
                           snapshot["memory_mib"]<=512 and snapshot["utilization_pct"]<=5)
    return snapshot


def execute(config,expected):
    validate_development(config)
    if not os.path.ismount("/data") or any(p.resolve()!=p for p in (LOGS,RESULTS,CHECKPOINT)):
        raise PermissionError("桥接输出必须位于固定持久空间")
    LOGS.mkdir(exist_ok=True)
    # 本锁只覆盖桥接入口；以启动前最新设备快照判定外部占用。
    with (LOGS/"launch.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (LOGS/"launch.json").exists() or RESULTS.exists() or CHECKPOINT.parent.exists():
            raise PermissionError("原生桥接只允许一次独占启动")
        try:
            snapshot=gpu_snapshot()
        except (OSError,subprocess.SubprocessError,ValueError,RuntimeError) as exc:
            snapshot=dict(admitted=False,query_error=str(exc),utc=datetime.now(timezone.utc).isoformat())
        name=f"gpu-gate-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
        spec.write_new(LOGS/name,snapshot)
        if not snapshot["admitted"]:
            print(json.dumps(dict(status="gpu_gate_closed",snapshot=snapshot,snapshot_path=str(LOGS/name))))
            return
        RESULTS.mkdir(exist_ok=False)
        spec.write_new(LOGS/"launch.json",dict(status="exclusive_bridge_launch",pid=os.getpid(),utc=snapshot["utc"],
                                             gpu_gate_sha256=spec.digest((LOGS/name).read_bytes()),snapshot=snapshot,
                                             protocol_sha256=expected,window_hours=48))
        previous={}
        try:
            for stage in STAGES:
                stage_log=LOGS/stage
                stage_log.mkdir(exist_ok=False)
                env=dict(os.environ,CUDA_VISIBLE_DEVICES="" if stage=="register" else spec.UUID)
                env.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                           PYTHONDONTWRITEBYTECODE="1",CUBLAS_WORKSPACE_CONFIG=":4096:8",CUDA_CACHE_DISABLE="1",
                           PYTHONPYCACHEPREFIX=str(stage_log/"pycache"),
                           TMPDIR=str(stage_log),TRITON_CACHE_DIR=str(stage_log/"triton"),
                           TORCHINDUCTOR_CACHE_DIR=str(stage_log/"torchinductor"))
                cmd=[sys.executable,"-m",f"experiments.{spec.NAME}","worker",expected,stage,json.dumps(previous)]
                with (stage_log/"worker.log").open("x") as output:
                    subprocess.run(cmd,cwd=spec.ROOT,env=env,stdout=output,stderr=subprocess.STDOUT,check=True,
                                   timeout=config["stage_wall_seconds"][stage])
                receipt=RESULTS/stage/"receipt.json"
                previous[stage]=spec.digest(receipt.read_bytes())
                if (stage_log/"worker.log").read_text().splitlines()[-1]!=previous[stage]:
                    raise PermissionError("阶段标准输出与回执 SHA 不符")
                if stage=="register" and read_artifact(stage,previous[stage])["status"]!="registered":
                    break
        except (OSError,subprocess.SubprocessError,ValueError) as exc:
            spec.write_new(RESULTS/"completion.json",dict(status="technical_stop",completed=previous,reason=str(exc)))
            raise
        final_stage=next(reversed(previous))
        summary=dict(status=read_artifact(final_stage,previous[final_stage])["status"],completed=previous,
                     protocol_sha256=expected,stdout_gpu_gate=name)
        spec.write_new(RESULTS/"completion.json",summary)
        print(json.dumps(summary,ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser()
    action=parser.add_subparsers(dest="action",required=True)
    for mode in ("preflight","execute"):
        action.add_parser(mode).add_argument("expected")
    child=action.add_parser("worker")
    child.add_argument("expected")
    child.add_argument("stage",choices=STAGES)
    child.add_argument("previous",type=json.loads)
    args=parser.parse_args()
    if not sys.dont_write_bytecode:
        raise PermissionError("桥接入口要求 PYTHONDONTWRITEBYTECODE=1")
    if args.action=="worker":
        worker(args.expected,args.stage,args.previous)
    elif args.action=="preflight":
        config=bridge_inputs(args.expected)
        print(json.dumps(dict(status="cpu_preflight",layouts=validate_development(config),role_counts=spec.ROLES,
                              native_env_constructions=0,native_env_steps=0,gpu_contexts=0,
                              protocol_sha256=args.expected)))
    else:
        execute(bridge_inputs(args.expected),args.expected)


if __name__=="__main__":
    main()
