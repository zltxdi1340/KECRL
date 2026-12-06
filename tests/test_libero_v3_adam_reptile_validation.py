"""Targeted zero-payload checks for the validation-only admission and math."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments import audit_libero_v3_adam_reptile_validation as audit
from experiments import libero_v3_adam_reptile_validation_algorithm as alg
from experiments import libero_v3_adam_reptile_validation_eval as ev
from experiments import libero_v3_adam_reptile_validation_protocol as p
from experiments import run_libero_v3_adam_reptile_validation as train
from src.algorithms import libero_bc_adam_reptile_v1 as source
from test_libero_v3_inner_horizon_execution import TinyConstantGenerator
from test_libero_v3_source_abc_execution import TinyPolicy,tiny_validate


def test_budget_and_pins():
    b=p.budget()
    assert (b['source_outer'],b['source_inner'],b['source_backward'])==(1800,78000,88200)
    assert b['source_gradients_by_arm']=={p.A:0,p.C:6000,p.R:60000,p.W:22200}
    assert (b['warm_prefix_matches'],b['source_checkpoints'],b['target_checkpoints'])==(420,9,24)
    cfg=p.make_science()
    assert set(p.declared_inputs(cfg,phase='eval'))=={'2','6'}
    assert set(p.declared_inputs(cfg,phase='train')['sources'])=={'0','1','2','3','4','6','7'}


def test_nine_checkpoint_and_scope_barrier(tmp_path):
    cfg=dict(checkpoints=str(tmp_path))
    gate=train.Admission(cfg)
    for task,role in [(2,'meta_support'),(6,'meta_support'),(5,'meta_support'),(0,'qualification')]:
        with pytest.raises(PermissionError):
            gate.admit(task,role)
    for ident in train.identities('source')[:-1]:
        gate.complete_source(ident,dict(path=str(train.checkpoint_path(cfg,'source',ident)),sha256='0'*64))
    with pytest.raises(PermissionError):
        gate.admit(2,'meta_support')
    ident=train.identities('source')[-1]
    gate.complete_source(ident,dict(path=str(train.checkpoint_path(cfg,'source',ident)),sha256='0'*64))
    gate.admit(2,'meta_support')
    gate.admit(6,'meta_support')
    for task,role in [(2,'meta_query'),(6,'meta_query'),(5,'meta_support'),(8,'meta_support'),(9,'meta_support')]:
        with pytest.raises(PermissionError):
            gate.admit(task,role)


def test_validation_whole_file_hash_denied_even_under_support_scope():
    cfg=p.make_science()
    inputs=p.declared_inputs(cfg,phase='train')
    gate=train.PayloadGate(cfg,inputs)
    item=inputs['sources']['2']
    gate.cache=(2,'meta_support',None)
    with pytest.raises(PermissionError):
        gate.operation(item['path'],'hash')


def test_independent_schedule_matches_role_index_streams():
    windows={(t,r):t+17+(r=='meta_query') for t in p.SOURCES for r in p.ROLES}
    windows.update({(t,'meta_support'):t+20 for t in p.TASKS})
    sizes={f'{t}:{r}':windows[t,r] for t in p.SOURCES for r in p.ROLES}
    bc,reptile,target=audit.plans(p.SEEDS[0],windows)
    assert bc==p.schedule(p.SEEDS[0],sizes)
    assert reptile==p.schedule(p.SEEDS[0],sizes,reptile=True)
    assert target[2]==p.schedule(p.SEEDS[0],{'support':22},task=2)


def test_five_task_reptile_pull_matches_independent_explicit_adam(monkeypatch):
    monkeypatch.setattr(alg,'validate_policy',tiny_validate)
    torch.manual_seed(4)
    model=TinyPolicy()
    candidate=TinyConstantGenerator(model,'C_pooled_bc_context_free')
    spis=[SimpleNamespace(parameter_binding={'task_id':t}) for t in p.SOURCES]
    start={n:v.detach().clone() for n,v in tiny_validate(model)}

    def loss(policy,label):
        return sum((v-label).square().mean() for _,v in tiny_validate(policy))

    monkeypatch.setattr(source,'bc_loss_v3',loss)
    endpoints=[]
    for spi in spis:
        tmp=deepcopy(model)
        params=[v for _,v in tiny_validate(tmp)]
        opt=torch.optim.Adam(params,lr=3e-4,betas=(.9,.999),eps=1e-8,weight_decay=0)
        for i in range(20):
            opt.zero_grad(set_to_none=True)
            loss(tmp,(spi.parameter_binding['task_id']+i)/40).backward()
            torch.nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        endpoints.append(dict(tiny_validate(tmp)))
    def direct(fn):
        return fn()
    telemetry=alg.reptile_step(candidate,spis,lambda spi,i:(spi.parameter_binding['task_id']+i)/40,
                               learn=direct,update=direct,inner_step=direct)
    for k,v in tiny_validate(model):
        delta=sum(endpoint[k].detach()-start[k] for endpoint in endpoints)/5
        assert torch.equal(v,start[k].clone().add_(delta,alpha=.25))
    assert len(telemetry['pairwise_cosines'])==10
    assert all(0<r['net_displacement']<=r['cumulative_path_length'] for r in telemetry['tasks'])


@pytest.mark.parametrize('winner',[None,p.R,p.W])
def test_independent_gate_and_heldout_never_automatically_opened(winner):
    rows=[dict(job,success=job['arm']==winner and job['initial_state_index']<2) for job in p.jobs()]
    rec=p.decision(rows)
    assert rec==ev.independent_decision(rows)
    assert rec['passing_candidates']==([winner] if winner else [])
    assert rec['primary_passed']==(winner==p.R)
    assert rec['heldout_authorized'] is rec['qualification_authorized'] is False
