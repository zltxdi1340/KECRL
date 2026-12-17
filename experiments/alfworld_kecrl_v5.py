"""Ten-arm ALFWorld v5 development runner. All game access is train-only."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import multiprocessing as mp
import os
from pathlib import Path
from time import monotonic

import torch

from experiments.alfworld_kecrl_planner_v1 import TaskGoal
from experiments.alfworld_kecrl_skills_v1 import Decision
from experiments.alfworld_kecrl_v4_control import APPLIANCES, InstanceDetector, atom, category, choices, dispatch, qualify, request, route
from experiments.alfworld_kecrl_v4_driver import BoundSkills, Candidate, prepared_precondition
from experiments.alfworld_kecrl_v4_formal import prepared_inputs
from experiments.alfworld_kecrl_v5_baselines import (
    CausalHRL, Experience, FixedRules, METHODS, MTSGI, ModularRouter, NEURAL, ReplayAgent,
    RULE_LEARNERS, SCOPES, PublicHistory, SharedPolicy, StripsRL, UnverifiedRuleUpdate, goal_context, progress_score, public_action_batch,
)
from experiments.alfworld_kecrl_v5_env import (
    ROOT, V5, Noise, check_game, contract_case, floor_of, follow, hand_empty, instruction, native, public_commands, sandbox,
)
from experiments.alfworld_kecrl_v5_statistics import Posterior, compare_intervals, sign_flip_lower_bound
from src.environments.alfworld_kecrl_adapter_v1 import InteractionLedger, Truth


CONFIG = ROOT/"configs/alfworld_kecrl_v5_protocol.json"
PREP = ROOT/"results/alfworld-kecrl-v1/v4-cpu-preparation-check/prepared"
FREEZE = ROOT/"configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json"
SOURCE = ROOT/"configs/alfworld_kecrl_v1_stage1_binding_v38.json"
SEED0 = 2026121101
SLOT_OF = {"countertop":"P0","sidetable":"P1","microwave":"H0","fridge":"C0"}
PROBE_LIMIT = 16


def read(path, wanted=None):
    path = Path(path)
    root = ROOT
    for bit in path.relative_to(ROOT).parts:
        root /= bit
        if root.is_symlink():
            raise PermissionError("v5 inputs must have physical repository paths")
    raw = path.read_bytes()
    if wanted and sha256(raw).hexdigest() != wanted:
        raise PermissionError(f"pinned input changed: {path.name}")
    return json.loads(raw)


def write(path, value):
    payload = (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode()
    with path.open("xb") as handle:
        handle.write(payload)
    path.chmod(0o444)


def matrix(config, *, smoke=False):
    seeds = config["seeds"][:1] if smoke else config["seeds"]
    axes = [(m, order, "trivalent", 0., 0.) for order in (["default"] if smoke else config["orders"]) for m in METHODS]
    for arm in config["noise"]["key_arms"]:
        method,mode = arm.split(":")
        axes.extend((method,"default",mode,fp,0.) for fp in config["noise"]["fp"])
        axes.extend((method,"default",mode,0.,drop) for drop in config["noise"]["dropout"])
    return [(seed,*axis) for seed in seeds for axis in dict.fromkeys(axes)]


def cpu(seed=0):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.version.cuda is not None:
        raise PermissionError("a CPU-only PyTorch build and hidden CUDA are mandatory")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)


def unique(rows):
    return {row["game"]:row for row in rows}


def seed_rank(seed, row):
    game = row["game"]
    return sha256(f"{seed}:{game}".encode()).digest(), game


def prepared_seed(seed, pool):
    if seed in pool:
        return pool[seed]
    # Only pool equivalent role/slot entries, keeping the independent floor split.
    plan, selected = {}, {}
    for slot in next(iter(pool.values()))["plan"]:
        plan[slot] = {}
        for role in ("training","qualification","evaluation"):
            rows = unique(row for p in pool.values() for row in p["plan"][slot][role])
            ordered = sorted(rows.values(),key=lambda row:seed_rank(seed,row))
            if role == "qualification":
                per_floor = {}
                for row in ordered:
                    per_floor.setdefault(row["floor"],row)
                ordered = list(per_floor.values())
            else:
                ordered = ordered[:2]
            plan[slot][role] = ordered
            if role != "evaluation":
                selected.update((row["game"],role) for row in ordered)
    records = unique(item for p in pool.values() for item in p["records"])
    return dict(plan=plan,records=[records[game] for game in selected])


def input_bundle(seed):
    frozen = read(FREEZE,"63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924")
    bound = read(SOURCE,"77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4")
    from experiments.alfworld_kecrl_v4_custody import prepared_science_sha
    pool = {}
    for shared in range(SEED0,SEED0+5):
        path = PREP/f"{shared}.json"
        data = read(path)
        if prepared_science_sha(data) != frozen["prepared_seeds_science_sha256"][str(shared)]:
            raise PermissionError("paired public preparation changed")
        pool[shared] = data
    prepared = prepared_seed(seed,pool)
    roles = defaultdict(set)
    all_games = []
    for rows in prepared["plan"].values():
        for role, games in rows.items():
            roles[role].update(floor_of(row["game"]) for row in games)
            all_games.extend(row["game"] for row in games)
            for row in games:
                check_game(row)
    if len(set(all_games)) != len(all_games) or len(set.union(*roles.values())) != sum(map(len,roles.values())):
        raise PermissionError("development roles overlap")
    ordinary, interventions, occupied = {}, {}, set(all_games)
    for scope,slot in SLOT_OF.items():
        table = "surface_probe" if scope in {"countertop","sidetable"} else "probe"
        original = []
        # Keep surface recipes before allocation of thermal games to prevent cross-use.
        for s in range(SEED0,SEED0+5):
            slots = bound["runs"][f"Full:{s}:default:0:trivalent"]
            original.extend(slots[slot][table])
        bank = sorted(unique(original).values(),key=lambda row:seed_rank(seed,row))
        bank = [row for row in bank if row["game"] not in occupied and floor_of(row["game"]) not in set.union(*roles.values())]
        if len(bank) < 2:
            raise RuntimeError(f"too few independent acquisition games for {scope}")
        ordinary[scope] = bank[0]
        interventions[scope] = []
        floors = {floor_of(bank[0]["game"])}
        # Thermal confirmation must see enough independent floors when available.
        for row in bank[1:]:
            floor = floor_of(row["game"])
            if floor not in floors and len(interventions[scope]) < PROBE_LIMIT:
                floors.add(floor)
                interventions[scope].append(row)
        if not interventions[scope] and table == "surface_probe":
            interventions[scope] = bank[1:2]
        if not interventions[scope]:
            raise RuntimeError("no bound intervention witness")
        for row in [ordinary[scope],*interventions[scope]]:
            check_game(row)
            occupied.add(row["game"])
    return prepared, ordinary, interventions


class KnowledgeRules(FixedRules):
    def __init__(self, enabled):
        super().__init__()
        self.enabled = enabled
        self.banks = {scope:Posterior() for scope in (*SCOPES,"closed_container")}
        self.withdrawn = set()
        self.history = defaultdict(list)

    def pair(self, scope, control, contrast, floor):
        if not self.enabled:
            return
        value = int(contrast) if control is True and contrast is not None else "bottom"
        before = self.banks[scope].snapshot()["status"]
        self.banks[scope].record(value,floor)
        decision = self.banks[scope].snapshot()
        # A validated fixed-surface witness refutes the universal prior.
        # Confirmation of a replacement still uses the exact sample threshold.
        if scope in {"countertop","sidetable"}:
            release = decision["support"] > 0
        else:
            release = decision["status"] == "confirmed"
        self.history[scope].append(dict(floor=floor, value=value, status_before=before, status=decision["status"],
                                        gate_open=release, previously_open=scope in self.withdrawn))
        if release != (scope in self.withdrawn):
            self.updates[scope] += 1
        if release:
            self.withdrawn.add(scope)
        else:
            self.withdrawn.discard(scope)

    def rule(self, req):
        operation,scope = req.key.operation,category(req.receptacle)
        mechanism="closed_container" if scope in {"drawer","cabinet"} and operation=="move" else scope
        if mechanism in self.withdrawn and (mechanism=="closed_container" or SCOPES.get(scope)==operation):
            return (frozenset(),)
        return super().rule(req)


def make_method(method, seed):
    rules = {"STRIPS-RL":StripsRL,"MTSGI":MTSGI,"Unverified-Rule-Update":UnverifiedRuleUpdate,"Causal HRL":CausalHRL}
    if method in rules:
        return rules[method](),None
    if method in NEURAL:
        return FixedRules(),(ReplayAgent if method=="ER-CRL" else ModularRouter)(seed)
    return KnowledgeRules(method in {"K-only","Full"}),None


def effect(obs, req):
    value = obs.detect(req.target)
    return None if value is Truth.UNKNOWN else value is Truth.TRUE


def primitive(row, destination):
    obj = row["object_id"]
    if row["action"] == "move":
        return f"move {obj} to {destination}",atom("In",obj,destination)
    kind = {"heat":"Heated","cool":"Cooled"}[row["action"]]
    return f"{row['action']} {obj} with {destination}",atom(kind,obj)


def branch(ledger,row,control,noise):
    closed_container = row.get("scope") == "closed_container"
    surface = "surface" in row and not closed_container
    destination = (row["control"] if control else row["surface"]) if surface else row["control"] if closed_container else row["appliance"]
    with native(ledger,row["game"],"probe") as ep:
        prefix = list(row["prefix"])
        if surface or closed_container:
            prefix.append(f"go to {destination}")
        obs = follow(ep,"v5-pair",prefix)
        if obs is None:
            return None
        opened = atom("Open",destination)
        wanted = Truth.TRUE if control else Truth.FALSE
        if obs.detect(opened) is not wanted and (control or not surface):
            step = ep.step(f"{'open' if control else 'close'} {destination}")
            if step.terminated or step.truncated:
                return None
            obs = step.observation
        action,target = primitive(row,destination)
        held, at = atom("Holding",row["object_id"]),atom("At",destination)
        fixed = not surface or control or ep._detector.scope(destination) == "fixed_surface"
        if not fixed or not obs.permits(((held,Truth.TRUE),(at,Truth.TRUE),(opened,wanted),(target,Truth.FALSE))):
            return None
        result = ep.step(action)
        after = result.observation
        invariant = ((at,Truth.TRUE),(opened,wanted)) if surface or closed_container and control else ((at,Truth.TRUE),(held,Truth.TRUE),(opened,wanted))
        if result.truncated or not after.permits(invariant) or surface and after.detect(target) is not Truth.TRUE:
            return None
        value = noise.apply(after).detect(target)
        return None if value is Truth.UNKNOWN else value is Truth.TRUE


def choose_scope(scope,row):
    if row["action"] != SCOPES[scope] or category(row.get("surface",row.get("appliance", ""))) != scope:
        raise PermissionError("wrong bound acquisition scope")


def ordinary_transition(ledger,row,scope,rules,noise,actor):
    choose_scope(scope,row)
    dest = row.get("surface",row.get("appliance"))
    with native(ledger,row["game"],"training") as ep:
        prefix = [*row["prefix"]]
        if "surface" in row:
            prefix.append(f"go to {dest}")
        episode_intro=ep.reset("v5-training-opportunity")
        obs=episode_intro
        for command in prefix:
            transition=ep.step(command)
            if transition.terminated or transition.truncated:
                return
            obs=transition.observation
        if scope in {"microwave","fridge"} and obs.detect(atom("Open",dest)) is Truth.TRUE:
            closed = ep.step(f"close {dest}")
            if closed.terminated or closed.truncated:
                return
            obs = closed.observation
        req = request(row["action"],dest,obj=row["object_id"],detector=ep._detector,known={scope})
        if req is None:
            return
        # Every arm sees the same ordinary exploration action in a real game.
        seen = noise.apply(obs)
        allowed_before = rules.eligible(req,seen)
        step = ep.step(req.command)
        after = noise.apply(step.observation)
        reached = effect(after,req)
        rules.observe(req,seen,after,reached)
        mastered = reached is True
        if actor is not None:
            goal = TaskGoal.parse(episode_intro.text)
            candidates=public_commands(seen,ep._detector,clean=obs)
            if reached and req.command in candidates:
                rows=public_action_batch(seen,goal,candidates)
                idx=sorted(candidates).index(req.command)
                actor.learn([Experience(rows,idx,.25,torch.ones(len(rows))/len(rows),True)],updates=3)
        return dict(scope=scope, reached=reached, mastered=mastered,
                    allowed_before=allowed_before, allowed_after=rules.eligible(req,seen), native_steps=step.observation.turn)


def qualify_model(ledger,key,model,cases,*,shared=True):
    floors = {}
    for case in cases:
        floors.setdefault(case.floor,case)
    if len(floors)<3:
        return None
    actor = type(model).from_frozen(model.frozen(),torch.device("cpu")).eval().requires_grad_(False)
    receipts = []
    for case in list(floors.values())[:3]:
        with native(ledger,case.game,"qualification") as ep:
            before,req = contract_case(ep,case)
            label = "failure"
            if req and req.key==key and prepared_precondition(before,req,case.terminal):
                _,reason,_ = dispatch(ep,ep._detector,before,req,Candidate(key),actor.select,require_native=case.terminal,
                                      policy_obs=Noise(0,"qualification").apply(before) if shared else before)
                label = "success" if reason=="success" else "failure"
            receipts.append((case.floor,key,label))
    return qualify(key,model.frozen(),receipts)


def guarded_step(ep, req, model, clean, observed, commands):
    if not clean.permits((*req.start,*req.hold)):
        return None,"pre_guard"
    choice = model.select(observed,req,commands)
    if choice != req.command:
        return None,"binding_rejected"
    step = ep.step(choice)
    after = step.observation
    hold_ok = after.permits(req.hold)
    ep._ledger.events[-1]["public_guard"] = {"pre_verified":True,"post_verified":hold_ok,"operation":req.key.operation}
    return step,("success" if after.detect(req.target) is Truth.TRUE else "failure") if hold_ok else "hold_unverified"


def planning_options(goal, clean, observed, detector, rules, available, models, attempted, visits, closed_audit=None):
    known=set(SCOPES)-{"microwave","fridge"}
    if isinstance(rules, KnowledgeRules):
        known.update(rules.withdrawn)
    elif isinstance(rules,CausalHRL):
        known.update(scope for scope in ("microwave","fridge") if rules.released(scope))
    elif not isinstance(rules, FixedRules) or type(rules) is not FixedRules:
        # Learned eligibility is checked separately on executable transform options.
        known.update(("microwave","fridge"))
    desired,exploration=route(goal,observed,detector,frozenset(known))
    desired_options=list(desired)
    if isinstance(rules,KnowledgeRules):
        # A testing mechanism uses the physical opening path even when the
        # decision view masks the publicly known closed state.
        for option in desired:
            r=option.receptacle
            if (option.key.operation in ("heat","cool") and category(r) not in known
                    and clean.detect(atom("At",r)) is Truth.TRUE and clean.detect(atom("Open",r)) is not Truth.TRUE):
                if opening:=request("open",r,detector=detector):
                    desired_options.append(opening)
    options={}
    for option in (*desired_options,*exploration):
        r=option.receptacle
        if (closed_audit is not None and option.key.operation=="move" and option.key in models
                and category(r) in {"cabinet","drawer"} and clean.detect(atom("Open",r)) is Truth.FALSE
                and rules.eligible(option,clean if isinstance(rules,KnowledgeRules) else observed)):
            closed_audit.add(r)
        if (option.command not in available or option.key not in models
                or (option.command,clean.facts) in attempted
                or not clean.permits((*option.start,*option.hold))
                or not rules.eligible(option,clean if isinstance(rules,KnowledgeRules) else observed)):
            continue
        options.setdefault(option.command,(option in desired_options,option))
    return sorted(options.values(),key=lambda item:(
        not item[0],
        visits[item[1].receptacle] if not item[0] else 0,
        -rules.preference(item[1],goal_context(goal,observed)),
    ))


def episode(ledger, game, rules, actor, models, noise, horizon, training=False, *,
            qualification=False, slot_number=0, origins=None, module_uses=None, opener=None):
    kind = "qualification" if qualification else "training" if training else "reuse"
    with (opener or native)(ledger,game,kind,horizon) as ep:
        clean = ep.reset("v5-paired")
        goal = TaskGoal.parse(clean.text)
        task = instruction(clean)
        transitions, attempted = [], set()
        counters, visits = Counter(), Counter()
        solved = False
        history=PublicHistory() if actor is not None else None
        milestones=set()
        digest=sha256()
        for _ in range(horizon):
            observed = noise.apply(clean,task)
            available = public_commands(observed,ep._detector,clean=clean)
            if actor is not None:
                if not available:
                    break
                commands = sorted(available)
                rows = public_action_batch(observed,goal,available,visits,history=history)
                idx,behavior = actor.act(rows,training)
                command,req = commands[idx],available[commands[idx]]
                step = ep.step(command)
            else:
                blocked_closed=set()
                proposed=planning_options(goal,clean,observed,ep._detector,rules,available,models,attempted,visits,blocked_closed)
                counters["closed_proposals_guard_blocked"]+=len(blocked_closed)
                step = None
                for _,req in proposed:
                    attempted.add((req.command,clean.facts))
                    model = models[req.key]
                    step,out = guarded_step(ep,req,model,clean,observed,tuple(sorted(available)))
                    counters[out] += 1
                    if step is not None:
                        if not training and module_uses is not None and origins[req.key]<slot_number:
                            module_uses[req.key.operation] += 1
                        break
                if step is None:
                    break
                command=req.command
                if blocked_closed:
                    counters["charged_steps_after_closed_proposal_block"]+=1
                    counters["charged_open_repair_after_closed_proposal"]+=req.key.operation=="open" and req.receptacle in blocked_closed
            before_clean=clean
            clean = step.observation
            visits[req.receptacle]+=command.startswith("go to ")
            digest.update(repr((command,clean.text,step.reward,step.terminated,step.truncated)).encode())
            after = noise.apply(clean,task)
            if history is not None:
                history.record(goal,observed,command,req,after)
            reached = effect(after,req)
            transition_success = reached is True and effect(observed,req) is False and command == req.command
            counters["completed_skill"] += transition_success
            positive=progress_score(goal,clean)-progress_score(goal,before_clean)
            counters["subgoal_progress"] += positive>0
            if positive>0:
                phase=goal_context(goal,clean)
                if phase[1]:
                    milestones.add("hold_task_object")
                if goal.transform and phase[1] and phase[2]:
                    milestones.add("transform_task_object")
                if phase[3]>goal_context(goal,before_clean)[3]:
                    milestones.add("place_task_object")
            if step.terminated and step.reward==1:
                milestones.add("native_task_complete")
            if command.split()[0] in ("open","heat","cool","move"):
                counters[f"{command.split()[0]}:{category(req.receptacle)}"]+=1
            if clean.text.strip().lower()=="nothing happens.":
                counters["native_rejected"]+=1
            if training:
                if isinstance(rules,CausalHRL):
                    next_opts=() if step.terminated or step.truncated else [
                        option for _,option in planning_options(goal,clean,after,ep._detector,rules,
                        public_commands(after,ep._detector,clean=clean),models,attempted,visits)]
                    rules.update_option(req,goal_context(goal,observed),step.reward,positive>0,
                                        next_opts,goal_context(goal,after),step.terminated or step.truncated)
                else:
                    rules.observe(req,observed,after,reached)
                if actor is not None:
                    reward = float(step.reward) + positive - .02 - .05*(clean.text.strip().lower()=="nothing happens.")
                    transitions.append((rows,idx,reward,behavior,command.split()[0]))
            if step.terminated or step.truncated:
                solved = bool(step.terminated and step.reward==1 and (actor is not None or out=="success"))
                break
            if actor is None and out=="hold_unverified":
                break
        if actor is not None and training:
            returns,acc = [],0.
            for rows,idx,reward,behavior,verb in reversed(transitions):
                acc = reward+.95*acc
                returns.append(Experience(rows,idx,acc,behavior,action_type=verb))
            actor.learn(list(reversed(returns)),updates=actor.online_updates)
        return solved,dict(counters),dict(steps=clean.turn,trace_sha256=digest.hexdigest(),milestones=sorted(milestones))


def fit_slot(training, qualification, ledger, skills, models, position, noise, updates):
    by_family, keys = defaultdict(list), []
    for _,key,record in training:
        by_family[key.family].append(replace(record,observation=noise.apply(record.observation)))
        keys.append(key)
    fitted = {}
    for family, lessons in by_family.items():
        model = skills.instantiate(family)
        for _ in range(updates):
            skills.adapt(model,lessons)
        fitted[family] = model
    for key in dict.fromkeys(keys):
        if key not in models and key in qualification:
            if module := qualify_model(ledger,key,fitted[key.family],qualification[key]):
                models[key] = SharedPolicy.from_frozen(module.weights,torch.device("cpu")).eval().requires_grad_(False)
    skills.commit_sources(position,by_family)


def demonstrate(training, actor, noise, updates):
    experiences=[]
    intros={}
    for case,_,record in training:
        if task:=instruction(record.observation):
            intros[case.game]=task
    detectors={}
    for case,key,record in training:
        task=intros.get(case.game)
        if not task:
            continue
        clean=record.observation
        detector=detectors.setdefault(case.game,InstanceDetector())
        detector.instances=getattr(detector,"instances",{})
        # Restore the public instance descriptors from this frame. Cached
        # historical receipts include the declared instance kind of the action.
        if key.scope!="navigable":
            detector.instances[case.r]="openable_container" if key.scope=="openable_container" or (
                key.scope=="appliance" and category(case.r) in {"microwave","fridge"}) else "fixed_surface"
        obs=noise.apply(clean,task)
        opts=public_commands(obs,detector,clean=clean)
        if record.goal.command not in opts:
            continue
        rows=public_action_batch(obs,TaskGoal.parse(task),opts)
        experiences.append(Experience(rows,sorted(opts).index(record.goal.command),1.,torch.ones(len(rows))/len(rows),True))
    if experiences:
        actor.learn(experiences,updates=updates)


def complete_demonstrations(training, recipes, actor, noise):
    initial={case.game:record.observation.text for case,_,record in training
             if not case.prefix and record.observation.turn==0}
    samples=[]
    successes=0
    for game,text in initial.items():
        row=recipes.get(game)
        if row is None or not row["success"]:
            continue
        detector=InstanceDetector()
        detector.reset("v5-public-demonstration")
        clean=detector.observe(text)
        task=instruction(clean)
        goal=TaskGoal.parse(text)
        history=PublicHistory()
        for action in row["actions"]:
            observed=noise.apply(clean,task)
            available=public_commands(observed,detector,clean=clean)
            command=action["command"]
            clean=detector.observe(action["feedback"],command)
            after=noise.apply(clean,task)
            if command not in available:
                if not noise.fp and not noise.dropout:
                    raise ValueError("verified demonstration is absent from the common public batch")
                continue
            rows=public_action_batch(observed,goal,available,history=history)
            index=sorted(available).index(command)
            samples.append(Experience(rows,index,1.,torch.full((len(rows),),1/len(rows)),True,command.split()[0]))
            history.record(goal,observed,command,available[command],after)
        successes+=1
    if samples:
        actor.learn(samples,updates=actor.demo_updates)
    return dict(native_complete=successes,samples=len(samples))


def closed_ordinary(ledger,row,rules,noise,opened):
    game=row["game"]
    with native(ledger,game,"training") as ep:
        obs=follow(ep,"closed-ordinary",row["prefix"])
        if obs is None:
            return None
        r=row["control"]
        desired=Truth.TRUE if opened else Truth.FALSE
        if obs.detect(atom("Open",r)) is not desired:
            step=ep.step(f"{'open' if opened else 'close'} {r}")
            if step.terminated or step.truncated:
                return None
            obs=step.observation
        req=request("move",r,obj=row["object_id"],detector=ep._detector)
        if req is None or not obs.permits(((atom("Holding",row["object_id"]),Truth.TRUE),(atom("At",r),Truth.TRUE))):
            return None
        seen=noise.apply(obs)
        before=rules.eligible(req,seen)
        step=ep.step(req.command)
        after=noise.apply(step.observation)
        result=effect(after,req)
        rules.observe(req,seen,after,result)
        return dict(scope=category(r), opened=opened, clean_success=effect(step.observation,req),
                    observed_success=result, allowed_before=before, allowed_after=rules.eligible(req,seen),
                    eligible_with_clean_context=rules.eligible(req,obs), native_steps=step.observation.turn)


def router_qualification(ledger, actor, rules, plan, seed, slot, horizon):
    cases=plan[:3]
    if len(cases)!=3 or len({floor_of(item["game"]) for item in cases})!=3:
        return []
    receipts=[]
    actor.qualifying=True
    try:
        for item in cases:
            game=item["game"]
            solved,_,details=episode(ledger,game,rules,actor,{},Noise(seed,f"router-qualification:{slot}:{game}"),
                                     horizon,qualification=True)
            receipts.append(dict(floor=floor_of(game),passed=bool(details["milestones"]),
                                 milestones=details["milestones"],success=solved,steps=details["steps"]))
    finally:
        actor.qualifying=False
    return receipts


def cell(config, key, bundle, smoke, snapshot=None):
    seed,method,order,mode,fp,drop = key
    cpu(seed)
    started = monotonic()
    prepared,ordinary,interventions = bundle[:3]
    extra=bundle[3] if len(bundle)>3 else {}
    training,qualification,common = prepared_inputs(prepared["plan"],prepared["records"])
    budget = config["budget"]
    prepared_probes=extra.get("public_preparation_steps",0)
    demo_preparation=sum(r["physical_steps"] for r in extra.get("trajectory_demonstrations",()))
    common["steps"]["probe"]+=prepared_probes
    common["steps"]["training"]+=demo_preparation
    common["total"]+=prepared_probes+demo_preparation
    ledger = InteractionLedger(budget["total"]-budget["terminal_reserved"]-common["total"])
    rules,actor = make_method(method,seed)
    skills = None if actor is not None else BoundSkills(torch.device("cpu"),evolve=method in {"S-only","Full"},policy_type=SharedPolicy)
    models, pair_log, evaluations, ordinary_log = {}, [], [], []
    origins, qualified_sha = {}, {}
    module_uses = Counter()
    router_log, closed_log = [], []
    demo_records={entry["game"]:entry for entry in extra.get("trajectory_demonstrations",())}
    demo_log=[]
    if actor is not None:
        actor.update_limit=budget["neural_gradient_updates"]
        actor.batch=budget["neural_replay_minibatch"]
        actor.demo_updates=budget["neural_demo_updates_per_slot"]
        actor.online_updates=budget["neural_online_updates_per_episode"]
    flips = Counter()
    slots = ["P0","L0","W0","H0","C0","D0","W1","P1","C1","L1","H1","D1"]
    if order=="reverse":
        slots.reverse()
    updates = budget["development_adaptation_updates"] if smoke else budget["adaptation_updates"]
    horizon = budget["development_horizon"] if smoke else budget["episode"]

    def view(key):
        return Noise(seed,key,fp,drop,mode=="closed_world")

    def collect(item):
        flips.update(fp=item.fp_count, dropout=item.drop_count)

    for i,slot in enumerate(slots):
        rules.begin_task()
        if i==0:
            for row in extra.get("closed_container",[])[:PROBE_LIMIT]:
                for opened in (True,False):
                    observed=view(f"{row['game']}:ordinary-closed:{opened}")
                    if receipt:=closed_ordinary(ledger,row,rules,observed,opened):
                        closed_log.append(receipt)
                    collect(observed)
                if method in {"K-only","Full","Causal HRL"}:
                    control_noise,contrast_noise=(view(f"{row['game']}:{arm}") for arm in ("open","contrast"))
                    control=branch(ledger,row,True,control_noise)
                    contrast=branch(ledger,row,False,contrast_noise)
                    rules.pair("closed_container",control,contrast,floor_of(row["game"]))
                    pair_log.append(dict(scope="closed_container",floor=floor_of(row["game"]),control=control,contrast=contrast))
                    collect(control_noise)
                    collect(contrast_noise)
        for scope,when in SLOT_OF.items():
            if when != slot:
                continue
            obs_noise = view(f"{ordinary[scope]['game']}:ordinary")
            record = ordinary_transition(ledger,ordinary[scope],scope,rules,obs_noise,actor)
            if record:
                ordinary_log.append(record)
            collect(obs_noise)
            if method in {"K-only","Full","Causal HRL"}:
                bank=(*interventions[scope],*extra.get(scope,()))[:PROBE_LIMIT]
                game_rows = bank[:2] if smoke else bank
                for row in game_rows:
                    choose_scope(scope,row)
                    control_noise,contrast_noise = (view(f"{row['game']}:{branch_id}") for branch_id in ("open","contrast"))
                    control = branch(ledger,row,True,control_noise)
                    contrast = branch(ledger,row,False,contrast_noise)
                    rules.pair(scope,control,contrast,floor_of(row["game"]))
                    pair_log.append(dict(scope=scope,floor=floor_of(row["game"]),control=control,contrast=contrast))
                    collect(control_noise)
                    collect(contrast_noise)
        learning_view = view(f"{slot}:common-public")
        if actor is None:
            fit_slot(training[slot],qualification,ledger,skills,models,i,learning_view,updates)
            for model_key, model in models.items():
                if model_key not in origins:
                    origins[model_key]=i
                    qualified_sha[repr(model_key)]=sha256(model.frozen()).hexdigest()
        else:
            if demo_records:
                demo_log.append(dict(slot=slot,**complete_demonstrations(training[slot],demo_records,actor,learning_view)))
            else:
                demonstrate(training[slot],actor,learning_view,updates)
        collect(learning_view)
        for example in prepared["plan"][slot]["training"][:1 if smoke else 2]:
            episode_view = view(example["game"])
            episode(ledger,example["game"],rules,actor,models,episode_view,horizon,True)
            collect(episode_view)
        if isinstance(actor,ModularRouter):
            receipts=router_qualification(ledger,actor,rules,prepared["plan"][slot]["qualification"],seed,slot,horizon)
            common_milestones=sorted(set.intersection(*(set(r["milestones"]) for r in receipts))) if len(receipts)==3 else []
            allowed=bool(common_milestones)
            actor.end_task(allowed)
            if allowed:
                weights={k:v.detach().cpu() for k,v in actor.frozen[-1].state_dict().items()}
                from io import BytesIO
                stream=BytesIO()
                torch.save(weights,stream)
                qualified_sha[f"router:{slot}"]=sha256(stream.getvalue()).hexdigest()
            router_log.append(dict(slot=slot,qualified=allowed,common_milestones=common_milestones,receipts=receipts))
        if snapshot is not None:
            snapshot(slot,rules,actor,models)
        for example in prepared["plan"][slot]["evaluation"]:
            episode_view = view(example["game"])
            success,diagnostics,receipt = episode(ledger,example["game"],rules,actor,models,episode_view,horizon,
                                                   slot_number=i,origins=origins,module_uses=module_uses)
            evaluations.append(dict(slot=slot,episode_id=sha256(example["game"].encode()).hexdigest(),
                                    success=success,diagnostics=diagnostics,**receipt))
            collect(episode_view)

    native_steps = ledger.snapshot()
    if native_steps["resets"]["final_test"] or native_steps["total"]+common["total"]+budget["terminal_reserved"]>budget["total"]:
        raise PermissionError("shared budget or role violation")
    if sum(e["event"]=="step" for e in ledger.events)!=native_steps["total"] or len(evaluations)!=24:
        raise RuntimeError("incomplete v5 ledger or evaluation")
    knowledge = {scope:bank.snapshot() for scope,bank in rules.banks.items()} if isinstance(rules,KnowledgeRules) else {}
    return dict(key=key,successes=sum(row["success"] for row in evaluations),evaluations=evaluations,
                steps={k:v+common["steps"][k] for k,v in native_steps["steps"].items()},native=native_steps,
                runtime_rule_updates=dict(rules.updates),qualifications=len(models),knowledge=knowledge,
                neural_updates=actor.updates if actor is not None else skills.optimizer_steps,
                frozen_router_modules=len(getattr(actor,"frozen",[])),pairs=pair_log,ordinary=ordinary_log,corruption=dict(flips),
                public_acquisition_prep_steps=prepared_probes, trajectory_training_prep_steps=demo_preparation, trajectory_demonstrations=demo_log,
                knowledge_history=dict(getattr(rules,"history",{})),closed_ordinary=closed_log,router_qualification=router_log,
                qualified_module_sha256=qualified_sha,
                target_gradient_updates=actor.updates if actor is not None else skills.optimizer_steps["target"],
                spt_source_gradient_updates=0 if actor is not None else skills.optimizer_steps["source_gradients"],
                spt_source_optimizer_updates=0 if actor is not None else skills.optimizer_steps["source"],
                cross_slot_qualified_module_reuses=sum(module_uses.values()), duration=monotonic()-started)


def process_shard(args):
    index,jobs,config,bundles,output,smoke=args
    sandbox(output/f"worker-{index:02d}")
    summaries=[]
    from experiments.alfworld_kecrl_v5_seals import stage1_body, write_seal
    for ordinal,key in enumerate(jobs):
        summary = cell(config,key,bundles[key[0]],smoke)
        if not smoke:
            seal_path=output/f"worker-{index:02d}"/f"stage1-cost-{ordinal:03d}.json"
            summary["stage1_cost_sha256"]=write_seal(seal_path,stage1_body(summary))
        summaries.append(summary)
        print(f"shard {index:02d} {key} -> {summary['successes']}/24, {summary['duration']:.2f}s",flush=True)
    write(output/f"worker-{index:02d}"/"cells.json",summaries)
    return summaries


def estimate(config, smoke_rows, workers):
    times = {(method,mode,fp,drop): row["duration"] for row in smoke_rows
             for _,method,_,mode,fp,drop in [row["key"]]}
    full = matrix(config)
    estimated = [[] for _ in range(workers)]
    budget = config["budget"]
    # Estimate execution work separately from fixed backend reset/setup.
    # Use both the comparable-horizon floor and a conservative fully step-scaled envelope.
    factor = max((budget["episode"]*3)/(budget["development_horizon"]*2),
                 budget["adaptation_updates"]/budget["development_adaptation_updates"],
                 PROBE_LIMIT/2)
    for i,key in enumerate(full):
        _,method,order,mode,fp,drop = key
        estimated[i%workers].append(times[method,mode,fp,drop])
    base = max(map(sum,estimated))
    return dict(cells=len(full), workers=workers, matched_smoke_profile_seconds=base,
                step_scaled_upper_seconds=base*factor, upper_work_factor=factor,
                scoring_estimate_scope="train stage only")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=20)
    parser.add_argument("--smoke",action="store_true",required=True)
    args = parser.parse_args()
    target = args.output.absolute()
    allowed = ROOT/"logs/alfworld-kecrl-v5"
    if not target.is_relative_to(allowed) or target.resolve(strict=False)!=target or not 1<=args.workers<=20:
        raise PermissionError("bounded v5 output and worker count required")
    cpu()
    config = read(CONFIG)
    begin = monotonic()
    keys = matrix(config,smoke=True)
    bundles = {keys[0][0]:input_bundle(keys[0][0])}
    target.mkdir(parents=True,exist_ok=False)
    with mp.get_context("spawn").Pool(args.workers,maxtasksperchild=1) as pool:
        groups = pool.map(process_shard,[(i,keys[i::args.workers],config,bundles,target,True) for i in range(args.workers)])
    results = [item for group in groups for item in group]
    if len(results)!=len(keys) or {tuple(row["key"]) for row in results}!=set(keys):
        raise RuntimeError("static shard coverage failure")
    results.sort(key=lambda row:keys.index(tuple(row["key"])))
    write(target/"report.json", dict(runtime=monotonic()-begin,cells=results,workers=args.workers,
                                    estimate=estimate(config,results,args.workers),statistics=compare_intervals(),
                                    exact_holm_floor={n:sign_flip_lower_bound(10,n) for n in (7,8,9)}))
    required = [row for row in results if row["key"][1] in RULE_LEARNERS and not row["key"][4] and not row["key"][5]]
    for row in required:
        witnessed = {entry["scope"] for entry in row["ordinary"] if not entry["allowed_before"] and entry["allowed_after"]}
        if witnessed != set(SCOPES) or any(row["runtime_rule_updates"].get(scope,0)==0 for scope in SCOPES):
            raise RuntimeError(f"native guard authority acceptance failed: {row['key'][1]} {sorted(witnessed)}")


if __name__=="__main__":
    main()
