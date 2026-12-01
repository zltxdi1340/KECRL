"""Blank networks, invented tensors and outcomes; no research payload/SHA."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import builtins
import io
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments import libero_v3_context_free_abc_protocol as p
from experiments.libero_v3_source_abc_execution import tensor_hash, frozen_hash
from src.algorithms import libero_bc_fomaml_context_free_v3 as algo
from src.algorithms import libero_bc_fomaml_v3 as old_algo
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask, LiberoBCFOMAMLConfig
from src.skills import libero_pick_place_spt_context_free_v3 as spt
from src.skills import libero_pick_place_spt_v3 as old_spt


@pytest.fixture(autouse=True)
def deny_original_payloads(monkeypatch):
    def protect(opener):
        def call(path,*args,**kwargs):
            if isinstance(path,(str,bytes,os.PathLike)):
                value=Path(os.fsdecode(path)).resolve()
                if value.suffix.lower() in ['.pt','.pth','.h5','.hdf5','.npz','.npy','.pruned_init','.safetensors'] or value.is_relative_to(p.ROOT/'results'):
                    raise PermissionError('research payload and result content/SHA forbidden in scientific tests')
            return opener(path,*args,**kwargs)
        return call
    monkeypatch.setattr(builtins,'open',protect(builtins.open));monkeypatch.setattr(io,'open',protect(io.open))
    def no_download(*a,**k):raise PermissionError('downloads forbidden')
    monkeypatch.setattr(torch.hub,'load_state_dict_from_url',no_download)


def definitions():
    family=json.loads((p.ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    learning=json.loads((p.ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record=spt.build_context_free_spt(family,learning)
    spis={t:spt.instantiate_context_free_spi(record,family,learning,t)[0] for t in p.SOURCES}
    return family,learning,record,spis


@pytest.mark.parametrize('seed',p.SEEDS)
def test_real_blank_three_arm_exact_schema_initial_bytes_and_legacy_A(seed):
    family,learning,record,spis=definitions();cfg=p.make_science()['policy']
    cohorts=spt.make_context_free_abc(record,cfg,seed=seed,public_state=None)
    schemas=[];hashes=[];ids=[]
    for arm,generator in cohorts.items():
        route=generator.generator_route()
        assert sum(x.numel() for _,x in route)==1499144
        assert all(name.startswith('template.') for name,_ in route)
        assert not hasattr(generator,'context_to_action_head')
        schemas.append([(n,str(x.dtype),tuple(x.shape)) for n,x in route])
        hashes.append(tensor_hash(generator.state_dict()));ids.append({id(x) for _,x in route})
        assert generator.instantiate(spis[0]).context.numel()==0
    assert schemas[0]==schemas[1]==schemas[2] and len(set(hashes))==1
    assert not (ids[0]&ids[1] or ids[0]&ids[2] or ids[1]&ids[2])
    legacy=old_spt.make_v3_abc_generators(old_spt.build_v3_spt(family,learning),cfg,seed=seed,public_state=None)
    assert tensor_hash(cohorts[p.ARMS[0]].template.state_dict())==tensor_hash(legacy['A_original'].template.state_dict())
    if os.environ.get('KECRL_CF_PROOFS')=='1':
        p.write_new(p.LOG/f'isomorphism-{seed}.json',dict(seed=seed,trainable_parameters=1499144,
            context_parameters=0,schemas_identical=True,initial_state_hashes=hashes,
            independent_parameter_storage=True,legacy_A_policy_bytes_identical=True,original_payload_reads=0))


def test_constant_generator_ignores_context_and_task_identity_for_weights():
    _,_,record,spis=definitions();cfg=p.make_science()['policy']
    generator=spt.make_context_free_abc(record,cfg,seed=123,public_state=None)[p.ARMS[1]]
    before=tensor_hash(generator.state_dict())
    class ForbiddenContext(dict):
        def get(self,*a,**k):raise AssertionError('context must never be read')
        def __getitem__(self,key):raise AssertionError('context must never be read')
    zero=generator.instantiate(spis[0]).policy
    for task in p.SOURCES:
        spi=replace(spis[task],initialization_state=ForbiddenContext())
        policy=generator.instantiate(spi).policy
        assert tensor_hash(policy.state_dict())==tensor_hash(zero.state_dict())
    with torch.no_grad():zero.action_head.bias.add_(.1)
    assert tensor_hash(generator.state_dict())==before
    assert not torch.equal(zero.action_head.bias,generator.instantiate(spis[0]).policy.action_head.bias)


@pytest.mark.parametrize('task',[2,6,5,8,9,True,-1])
def test_real_generator_refuses_sealed_SPI_before_cloning(task):
    _,_,record,spis=definitions()
    # validate_spi does not construct or clone a Policy.
    generator=object.__new__(spt.ContextFreeLiberoSPT);generator.record=record
    spi=replace(spis[0],parameter_binding={**spis[0].parameter_binding,'task_id':task})
    with pytest.raises(PermissionError):generator.validate_spi(spi)


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.tensor(.1));self.frozen=nn.Parameter(torch.tensor(.7),requires_grad=False)
        self.register_buffer('running_mean',torch.zeros(1))
    def forward_feature_sequence(self,a,h,j,g):
        return self.weight.expand(*j.shape[:2],7),None


def tiny_validate(model):
    assert not model.frozen.requires_grad and model.frozen.grad is None
    return tuple((n,x) for n,x in model.named_parameters() if x.requires_grad)


class TinyGenerator(nn.Module):
    def __init__(self,arm):super().__init__();self.arm=arm;self.template=TinyPolicy()
    def generator_route(self):return tuple((n,x) for n,x in self.named_parameters() if x.requires_grad)
    def validate_spi(self,spi):
        task=spi.parameter_binding['task_id']
        if type(task) is not int or task not in p.SOURCES:raise PermissionError('sealed SPI')
        return task
    def instantiate(self,spi):self.validate_spi(spi);return SimpleNamespace(policy=deepcopy(self.template))


def batch(label):
    return dict(agentview_features=torch.zeros(1,2,1),eye_in_hand_features=torch.zeros(1,2,1),
        joint_states=torch.zeros(1,2,7),gripper_states=torch.zeros(1,2,2),
        actions=torch.full((1,2,7),label),valid_mask=torch.tensor([[True,False]]))


def task(identity,support=.2,query=.3):
    return LiberoBCMetaTask(SimpleNamespace(parameter_binding={'task_id':identity}),batch(support),batch(query))


@pytest.fixture
def tiny(monkeypatch):
    monkeypatch.setattr(algo,'validate_policy',tiny_validate)
    monkeypatch.setattr(old_algo,'validate_policy',tiny_validate)


@pytest.mark.parametrize('arm',p.ARMS[1:])
def test_analytic_first_order_gradient_and_identity_route(arm,tiny,monkeypatch):
    generator=TinyGenerator(arm);learner=algo.ContextFreeFirstOrderLearnerV3(generator,probe_task=0)
    calls=[];original=torch.autograd.grad
    def observed(loss,parameters,**kwargs):
        assert kwargs['create_graph'] is False and kwargs['allow_unused'] is False
        assert all(x.requires_grad for x in parameters)
        calls.append(tuple(parameters));return original(loss,parameters,**kwargs)
    monkeypatch.setattr(torch.autograd,'grad',observed)
    gradients,receipt=learner.task_gradients(task(1),arm)
    theta=float(generator.template.weight)
    if arm==p.ARMS[1]:
        adapted=theta-.001*2*(theta-.2);expected=2*(adapted-.3)
        assert abs(float(gradients[0])-expected*(1-2*.001))>1e-5
    else:expected=((2*(theta-.2))+(2*(theta-.3)))/2
    assert float(gradients[0])==pytest.approx(expected,abs=1e-7)
    assert len(calls)==2 and receipt['generator_vjp_calls']==0
    assert receipt['disposable_policy_sgd_updates']==int(arm==p.ARMS[1])
    assert float(generator.template.weight)==pytest.approx(.1) and generator.template.weight.grad is None


@pytest.mark.parametrize('arm',p.ARMS[1:])
def test_real_blank_source_update_changes_only_trainable_parameters(arm):
    _,_,record,spis=definitions();cfg=p.make_science()['policy']
    generator=spt.make_context_free_abc(record,cfg,seed=17,public_state=None)[arm]
    learner=algo.ContextFreeFirstOrderLearnerV3(generator,probe_task=0)
    before=tensor_hash(generator.template.state_dict());frozen=frozen_hash(generator.template)
    rng=torch.Generator().manual_seed(19)
    b=dict(agentview_features=torch.randn(1,1,512,4,4,generator=rng),eye_in_hand_features=torch.randn(1,1,512,4,4,generator=rng),
        joint_states=torch.zeros(1,1,7),gripper_states=torch.zeros(1,1,2),actions=torch.full((1,1,7),.2),valid_mask=torch.ones(1,1,dtype=torch.bool))
    tasks=[LiberoBCMetaTask(spis[t],b,b) for t in [1,3,4,7]]
    receipt=learner.step(tasks,arm)
    assert receipt['data_gradient_calls']==8 and receipt['generator_vjp_calls']==0
    assert frozen_hash(generator.template)==frozen and tensor_hash(generator.template.state_dict())!=before
    assert all(not x.requires_grad and x.grad is None for x in generator.template.visual_encoder.backbone.parameters())


def test_full_invented_double_fold_600_outer_9000_adaptations_and_probe_query_zero(tiny):
    total_outer=total_grad=total_inner=total_target=total_pullbacks=0;attempted_probe_queries=0
    for probe in [0,1]:
        gate=p.SourcePartitionGate(probe);cohorts={}
        for seed in p.SEEDS:
            original=TinyGenerator(p.ARMS[0]);cohorts[seed]={a:deepcopy(original) for a in p.ARMS}
            for arm,g in cohorts[seed].items():g.arm=arm
            assert len({tensor_hash(g.state_dict()) for g in cohorts[seed].values()})==1
            original_A=tensor_hash(cohorts[seed][p.ARMS[0]].state_dict())
            for arm in p.ARMS[1:]:
                generator=cohorts[seed][arm];learner=algo.ContextFreeFirstOrderLearnerV3(generator,probe_task=probe)
                initial_frozen=frozen_hash(generator.template)
                tasks=[task(t) for t in p.SOURCES if t!=probe]
                for t in p.SOURCES:
                    if t!=probe:
                        assert gate.plan_admits(t,'meta_support','source_update',0)
                        assert gate.plan_admits(t,'meta_query','source_update',30)
                for _ in range(50):
                    receipt=learner.step(tasks,arm);total_outer+=1;total_grad+=receipt['data_gradient_calls']
                    total_inner+=receipt['disposable_policy_sgd_updates'];total_pullbacks+=receipt['identity_pullbacks']
                assert frozen_hash(generator.template)==initial_frozen
                with pytest.raises(ValueError):learner.step(tasks,arm)
                gate.source_complete(seed,arm,50)
            assert tensor_hash(cohorts[seed][p.ARMS[0]].state_dict())==original_A
        for seed in p.SEEDS:
            assert gate.plan_admits(probe,'meta_support','probe_adaptation',0)
            for arm in p.ARMS:
                generator=cohorts[seed][arm];before=tensor_hash(generator.state_dict());fixed=frozen_hash(generator.template)
                result=algo.adapt500(generator,SimpleNamespace(parameter_binding={'task_id':probe}),lambda step:batch(.25))
                total_target+=result.updates
                assert len(result.losses)==500 and tensor_hash(generator.state_dict())==before
                assert frozen_hash(result.policy)==fixed
                gate.target_complete(seed,arm,500)
                with pytest.raises(PermissionError):gate.plan_admits(probe,'meta_query','probe_readout',30)
        assert gate.plan_admits(probe,'source_initial_0_19','closed_loop',19)
        def query_loader():
            nonlocal attempted_probe_queries
            attempted_probe_queries+=1
        with pytest.raises(PermissionError):gate.read(query_loader,task=probe,role='meta_query',purpose='probe_readout',index=30)
    assert (total_outer,total_grad,total_inner,total_pullbacks,total_target)==(600,4800,1200,2400,9000)
    assert attempted_probe_queries==0
    rows=[dict(**job,success=False) for job in p.episodes()]
    assert len(rows)==360 and p.decision(rows)['passed'] is False
    if os.environ.get('KECRL_CF_PROOFS')=='1':
        p.write_new(p.LOG/'human-flow.json',dict(kind='invented_scalar_two_fold_context_free_training',
            actual_source_outer_updates=total_outer,actual_data_gradient_calls=total_grad,
            actual_disposable_inner_updates=total_inner,actual_identity_pullbacks=total_pullbacks,
            actual_target_updates=total_target,generator_vjp_calls=0,probe_query_loader_calls=attempted_probe_queries,
            synthetic_boolean_episodes=len(rows),gate_passed=False,original_research_payload_reads=0,
            real_optimizer_updates=0,real_native_steps=0))


@pytest.mark.parametrize('probe',[0,1])
def test_probe_support_waits_for_all6_sources_and_query_stays_sealed(probe):
    gate=p.SourcePartitionGate(probe)
    with pytest.raises(PermissionError):gate.plan_admits(probe,'meta_support','probe_adaptation',0)
    for seed in p.SEEDS:
        for arm in p.ARMS[1:]:gate.source_complete(seed,arm,50)
    assert gate.plan_admits(probe,'meta_support','probe_adaptation',29)
    with pytest.raises(PermissionError):gate.plan_admits(1-probe,'meta_query','source_update',30)
    for seed in p.SEEDS:
        for arm in p.ARMS:gate.target_complete(seed,arm,500)
    with pytest.raises(PermissionError):gate.plan_admits(probe,'meta_query','probe_readout',49)
    with pytest.raises(PermissionError):gate.read(lambda:pytest.fail('science cannot read data'),task=probe,role='source_initial_0_19',purpose='closed_loop',index=0)


@pytest.mark.parametrize('task_id',[2,6,5,8,9,True,-1])
@pytest.mark.parametrize('role',['meta_support','meta_query','source_initial_0_19','qualification','reserved','final'])
def test_sealed_tasks_and_roles_rejected(task_id,role):
    with pytest.raises(PermissionError):p.SourcePartitionGate(0).plan_admits(task_id,role,'source_update')


@pytest.mark.parametrize('bad',['missing','duplicate','nonbool','wrong_arm','float_seed'])
def test_incomplete_merge_cannot_report_continuation(bad):
    rows=[dict(**job,success=False) for job in p.episodes()]
    if bad=='missing':rows.pop()
    elif bad=='duplicate':rows[0]=rows[1]
    elif bad=='nonbool':rows[0]['success']=0
    elif bad=='wrong_arm':rows[0]['arm']='B_fomaml'
    else:rows[0]['seed']=float(rows[0]['seed'])
    with pytest.raises(ValueError):p.decision(rows)


def test_original_thresholds_exact_pass_and_later_sealing():
    rows=[dict(**job,success=job['initial_state_index']<(7 if job['arm']==p.ARMS[1] else 6)) for job in p.episodes()]
    decision=p.decision(rows)
    assert decision['passed'] and all(x['net']==6 for x in decision['comparisons'].values())
    assert not decision['validation_authorized'] and not decision['heldout_authorized']
    assert not decision['active_SPT_accepted'] and not decision['module_registered']
    next(x for x in rows if x['arm']==p.ARMS[1] and x['success'])['success']=False
    assert p.decision(rows)['passed'] is False


def test_budget_source_and_policy_capacity_and_query_zero():
    cfg=p.make_science();b=cfg['budgets']
    assert b['policy_trainable_parameters']==b['generator_trainable_parameters']==1499144
    assert b['context_parameters']==b['generator_vjp_calls']==b['generator_gradient_coordinates']==b['target_query_forwards_max']==0
    assert b['source_outer_updates_B_prime']==b['source_outer_updates_C_prime']==300
    assert (b['source_outer_optimizer_updates'],b['source_data_gradient_calls'],b['target_adaptation_updates'])==(600,4800,9000)
    assert b['generator_optimizer_coordinate_writes']==600*1499144 and b['native_steps_max']==109800
    assert cfg['probe_query_role']=='sealed_for_entire_fold_training_and_evaluation'
    assert not cfg['execution_authorized']
    with pytest.raises(PermissionError):p.require_execution_binding()


def test_metadata_closure_does_not_open_research_provenance(monkeypatch):
    monkeypatch.setattr(p,'pin',lambda *_a,**_k:pytest.fail('declarations must not hash research lineage'))
    definitions=p.parent_definitions()
    assert len(definitions)==1042 and all(p.old.is_code_or_definition_path(x['path']) for x in definitions)


@pytest.mark.parametrize('bad',['A','probe','task_order','wrong_config'])
def test_source_learner_scope_and_fixed_settings_reject(bad,tiny):
    g=TinyGenerator(p.ARMS[0] if bad=='A' else p.ARMS[1])
    if bad=='A':
        with pytest.raises(ValueError):algo.ContextFreeFirstOrderLearnerV3(g,probe_task=0)
    elif bad=='wrong_config':
        with pytest.raises(ValueError):algo.ContextFreeFirstOrderLearnerV3(g,probe_task=0,config=LiberoBCFOMAMLConfig(inner_lr=.01))
    else:
        learner=algo.ContextFreeFirstOrderLearnerV3(g,probe_task=0)
        if bad=='probe':
            with pytest.raises(PermissionError):learner.task_gradients(task(0),g.arm)
        else:
            with pytest.raises(ValueError):learner.step([task(t) for t in [7,4,3,1]],g.arm)
