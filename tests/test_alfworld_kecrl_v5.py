"""CPU protocol checks for v5 public evidence, runtime guard authority and parity."""

from unittest.mock import patch

from collections import Counter

import pytest
import torch

from experiments.alfworld_kecrl_v4_control import InstanceDetector, atom, request
from experiments.alfworld_kecrl_v5 import CONFIG, KnowledgeRules, cpu, make_method, matrix, planning_options, read
from experiments.alfworld_kecrl_v5_baselines import MTSGI, ReplayAgent, ModularRouter, SharedPolicy, goal_context, minimal_dnf, public_action_batch, signature
from experiments.alfworld_kecrl_v5_env import Noise, hand_empty, local_train, public_commands
from experiments.alfworld_kecrl_v5_statistics import Posterior, compare_intervals, exact_interval
from src.environments.alfworld_kecrl_adapter_v1 import PublicObservation, Truth
from experiments.alfworld_kecrl_planner_v1 import TaskGoal

SCOPE = {"microwave":"heat","fridge":"cool","countertop":"move","sidetable":"move"}


def situation(scope,opened=Truth.FALSE):
    entity=f"{scope} 1"
    inf=InstanceDetector()
    inf.instances[entity]="openable_container" if scope in {"microwave","fridge"} else "fixed_surface"
    req=request(SCOPE[scope],entity,obj="apple 1",detector=inf,known={scope})
    before={atom("At",entity):Truth.TRUE,atom("Holding","apple 1"):Truth.TRUE,
            atom("Open",entity):opened,req.target:Truth.FALSE}
    after={**before,req.target:Truth.TRUE}
    if req.key.operation=="move":
        after[atom("Holding","apple 1")]=Truth.FALSE
    intro="Your task is to: put an apple in countertop."
    return req,PublicObservation(intro,1,tuple(before.items())),PublicObservation(intro,2,tuple(after.items()))


@pytest.fixture(autouse=True)
def single_cpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES","")
    cpu(19)


@pytest.mark.parametrize("arm",["STRIPS-RL","MTSGI","Unverified-Rule-Update"])
def test_relax_runtime_precondition_in_all_four_scopes(arm):
    rule,_=make_method(arm,19)
    for scope in SCOPE:
        req,left,right=situation(scope)
        assert not rule.eligible(req,left)
        rule.observe(req,left,right,True)
        assert rule.updates[scope]>0 and rule.eligible(req,left)
    if arm in {"STRIPS-RL","MTSGI"}:
        req,left,right=situation("countertop")
        open_req,opened,_=situation("countertop",Truth.TRUE)
        rule.observe(open_req,opened,opened,False)
        if arm=="MTSGI":
            rule.begin_task()
            assert rule.eligible(req,left) and not rule.eligible(open_req,opened)
        else:
            operator=rule.operators["move","countertop"]
            assert ("In",("o","r")) in operator.add and ("Holding",("o",)) in operator.delete


def test_unverified_can_tighten_after_ordinary_failures():
    rule,_=make_method("Unverified-Rule-Update",1)
    req,left,right=situation("fridge")
    rule.observe(req,left,right,True)
    assert rule.eligible(req,left)
    for _ in range(2):
        rule.observe(req,left,left,False)
    assert not rule.eligible(req,left) and rule.updates["fridge"]==2


def test_and_or_representation_and_cross_slot_transfer():
    a,b,c=("a",),("b",),("c",)
    clauses=minimal_dnf({frozenset((a,b)),frozenset((c,))},{frozenset((a,)),frozenset((b,)),frozenset()})
    assert set(clauses)=={frozenset((a,b)),frozenset((c,))}
    rule=MTSGI()
    req,left,right=situation("sidetable")
    rule.observe(req,left,right,True)
    rule.begin_task()
    assert rule.priors and not rule.local and rule.eligible(req,left)


def test_causal_hrl_has_its_own_evidence_and_values():
    with patch("experiments.alfworld_kecrl_v37_surface.SurfaceKnowledge",side_effect=AssertionError("legacy knowledge bank")):
        arm,_=make_method("Causal HRL",1)
        for scope in SCOPE:
            req,left,right=situation(scope)
            assert not arm.eligible(req,left)
            arm.pair(scope,True,True,11)
            context=("find",False,False,0)
            arm.update_option(req,context,0,True,(),context,False)
            assert arm.eligible(req,left) and arm.updates[scope]==1 and arm.preference(req,context)>0
        assert not hasattr(arm,"banks")


@pytest.mark.parametrize("cls",[ReplayAgent,ModularRouter])
def test_neural_agents_act_on_shared_trivalent_tensor(cls):
    agent=cls(1)
    req,left,_=situation("microwave")
    _,changed,_=situation("microwave",Truth.UNKNOWN)
    commands=(req.command,"look")
    inputs=[SharedPolicy.features(obs,req,req.key.family,commands) for obs in (left,changed)]
    assert inputs[0].shape==(2,256) and not torch.equal(*inputs)
    with patch.object(agent,"logits",wraps=agent.logits) as spy:
        for rows in inputs:
            agent.act(rows,False)
        assert spy.call_count==2
        assert all(call.args[0] is rows for call,rows in zip(spy.call_args_list,inputs,strict=True))
    if isinstance(agent,ModularRouter):
        agent.end_task(True)
        assert all(not p.requires_grad for p in agent.frozen[0].parameters())


def test_exact_gate_and_unknown_do_not_enter_denominator():
    assert exact_interval(0,0)==pytest.approx((.025,.975))
    assert any(row["exact_status"]!=row["legacy_status"] for row in compare_intervals())
    bank=Posterior()
    bank.record("bottom",1)
    assert bank.snapshot()["undecided"]==1 and bank.snapshot()["counterevidence"]==0
    req,left,_=situation("fridge")
    assert Noise(1,"a",closed=True).apply(PublicObservation("",1,())).detect(req.target) is Truth.FALSE
    assert Noise(1,"a").apply(PublicObservation("",1,())).detect(req.target) is Truth.UNKNOWN
    tri,cw=KnowledgeRules(True),KnowledgeRules(True)
    tri.pair("fridge",True,None,1)
    cw.pair("fridge",True,False,1)
    assert tri.banks["fridge"].snapshot()["counterevidence"]==0
    assert cw.banks["fridge"].snapshot()["counterevidence"]==1


def test_noisy_view_masks_only_declared_axis_and_hides_clean_feedback():
    req,before,after=situation("fridge")
    fake = PublicObservation(before.text+" The fridge 1 is closed.",before.turn,before.facts)
    draws={}
    for fp,drop in ((.2,0),(0,.2)):
        observations=[]
        for key in range(128):
            left=Noise(7,key,fp,drop).apply(fake)
            assert left==Noise(7,key,fp,drop).apply(fake)
            assert " is closed" not in left.text
            observations.append(left.detect(atom("Open",req.receptacle)))
        draws[fp,drop]=set(observations)
    assert draws[.2,0]=={Truth.FALSE,Truth.TRUE}
    assert draws[0,.2]=={Truth.FALSE,Truth.UNKNOWN}
    after0=Noise(7,0).apply(after)
    assert after0.detect(req.target) is Truth.TRUE


def test_matrix_and_train_only():
    config=read(CONFIG)
    assert len(matrix(config))==510 and len(matrix(config,smoke=True))==41
    for p in ("valid_unseen/a/b/game.tw-pddl","train/a/../game.tw-pddl","/data/a"):
        with pytest.raises(PermissionError):
            local_train(p)


def test_public_batch_breaks_entity_collapse_and_shares_take_filter():
    detector=InstanceDetector()
    detector.instances=dict.fromkeys(("countertop 1","countertop 2"),"fixed_surface")
    facts={atom("At","countertop 1"):Truth.TRUE,atom("At","countertop 2"):Truth.FALSE,
           atom("Holding","apple 1"):Truth.TRUE,atom("In","pear 1","countertop 1"):Truth.TRUE}
    facts.update((atom("At",f"cabinet {i}"),Truth.FALSE) for i in range(1,29))
    obs=PublicObservation("Your task is to: put an apple in countertop.",0,tuple(facts.items()))
    goal=TaskGoal.parse(obs.text)
    options=public_commands(obs,detector,clean=obs)
    matrix_rows=public_action_batch(obs,goal,options)
    indices=[list(sorted(options)).index(f"go to cabinet {i}") for i in range(1,29)]
    assert len(torch.unique(matrix_rows[indices],dim=0))==28
    assert "take pear 1 from countertop 1" not in options
    assert hand_empty(obs) is Truth.FALSE
    facts[atom("Holding","apple 1")]=Truth.FALSE
    empty=PublicObservation(obs.text,1,tuple(facts.items()))
    assert "take pear 1 from countertop 1" in public_commands(empty,detector,clean=empty)
    assert hand_empty(empty) is Truth.TRUE


def test_causal_option_bootstrap_uses_only_planner_eligible_successors():
    arm,_=make_method("Causal HRL",1)
    a,b,c=[request("go",name) for name in ("countertop 1","countertop 2","desk 1")]
    # Use distinct categories to make the off-plan option's inflated value explicit.
    b=request("go","shelf 1")
    phase=("find",False,True,0)
    next_phase=("place",True,True,0)
    arm.q[next_phase,signature(b)]=1.
    arm.q[next_phase,signature(c)]=50.
    arm.update_option(a,phase,0.,True,(b,),next_phase,False)
    assert arm.preference(a,phase)==pytest.approx(.2*.95)
    assert arm.preference(a,next_phase)==0
    arm.update_option(a,phase,0.,True,(),next_phase,True)
    assert arm.preference(a,phase)==pytest.approx(.2*.95*.8)


def test_fp_closed_negative_gate_and_missing_reaches_runtime():
    closed=KnowledgeRules(True)
    for i,value in enumerate((False,True,False,False,False,False,False,False,False,False)):
        closed.pair("closed_container",True,value,i)
    assert closed.banks["closed_container"].snapshot()["status"]=="rejected"
    assert "closed_container" not in closed.withdrawn
    tri,binary=KnowledgeRules(True),KnowledgeRules(True)
    for i,value in enumerate([True]*6+[None]*2):
        tri.pair("microwave",True,value,i)
        binary.pair("microwave",True,False if value is None else value,i)
    assert "microwave" in tri.withdrawn and "microwave" not in binary.withdrawn
    assert binary.history["microwave"][-1]["status_before"]=="testing"
    req,state,_=situation("microwave")
    goal=TaskGoal("apple","countertop","Heated")
    detector=InstanceDetector()
    detector.instances={"microwave 1":"openable_container"}
    opts=public_commands(state,detector,clean=state)
    models={r.key:object() for r in opts.values()}
    a=planning_options(goal,state,state,detector,tri,opts,models,set(),Counter())
    b=planning_options(goal,state,state,detector,binary,opts,models,set(),Counter())
    assert a[0][1].command==req.command
    assert b[0][1].command=="open microwave 1"


def test_mtsgi_can_condition_on_hand_context_unverified_does_not():
    detector=InstanceDetector()
    detector.instances={"countertop 1":"fixed_surface"}
    take=request("take","countertop 1",obj="apple 1",detector=detector)
    hand=(atom("Holding","pear 1"),Truth.FALSE)
    found=PublicObservation("",1,((atom("At","countertop 1"),Truth.TRUE),
                             (atom("In","apple 1","countertop 1"),Truth.TRUE),hand))
    occupied=PublicObservation("",1,(*found.facts[:-1],(hand[0],Truth.TRUE)))
    mtsgi,_=make_method("MTSGI",1)
    unverified,_=make_method("Unverified-Rule-Update",1)
    for model in (mtsgi,unverified):
        model.observe(take,found,found,True)
        model.observe(take,occupied,occupied,False)
        model.begin_task()
    assert mtsgi.eligible(take,found) and not mtsgi.eligible(take,occupied)
    assert unverified.eligible(take,found) and unverified.eligible(take,occupied)
