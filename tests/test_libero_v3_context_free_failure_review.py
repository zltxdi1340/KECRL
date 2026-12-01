"""Invented84 public archives, bounded frames, scalar checks and no real IO."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from experiments import libero_v3_context_free_failure_review as e
from experiments import analyze_libero_v3_context_free_failures as run
from experiments import audit_libero_v3_context_free_failures as audit
from experiments.analyze_libero_task7_v2_v3_crosscheck import crosscheck
from experiments.libero_v3_source_abc_execution import observation_summary
from test_libero_v3_source_abc_eval_recovery import human_only


def fake_rows():
    rows=[]
    for k,job in enumerate(e.parent.science.episodes()):
        selected=job['probe_task']==0 and (job['seed']==e.SEEDS[0] or (job['seed']==e.SEEDS[1] and job['initial_state_index']<8))
        arm=job['arm'];success=(arm!=e.ARMS[1]) if selected else True
        if selected and arm==e.ARMS[0] and job['initial_state_index']%2:success=False
        n=100+(k%17) if success else 300
        rows.append(dict(**job,success=success,terminal_step=n,reset={},archive=dict(path='never-read.npz',sha256='0'*64)))
    return rows


def arrays(row,arm_index):
    n=row['terminal_step'];t=np.arange(n+1,dtype=np.float32)
    q=np.tile((t/1000)[:,None],(1,7));q[:,0]+=row['initial_state_index']/100
    q[1:]+=arm_index/10000
    g=np.tile((.04-t/20000)[:,None],(1,2)).astype(np.float32)
    actions=np.tile(np.linspace(-.1,.1,n,dtype=np.float32)[:,None],(1,7));actions[:,0]+=arm_index/100
    actions[:,6]=np.where(np.arange(n)<40,1.,-1.)
    pixels=np.broadcast_to((np.arange(n+1,dtype=np.uint16)%256).astype(np.uint8)[:,None,None,None],(n+1,128,128,3)).copy()
    return dict(actions=actions,joint_states=q,gripper_states=g,rewards=np.zeros(n,np.float64),
        terminated=np.array([False]*(n-1)+[row['success']],bool),truncated=np.array([False]*(n-1)+[not row['success']],bool),
        agentview_rgb=pixels,eye_in_hand_rgb=pixels.copy())


def setup(root):
    root.mkdir(parents=True,exist_ok=False);rows=fake_rows();groups=e.selection(rows);assert len(groups)==28
    for group in groups:
        for j,item in enumerate(group['rows']):
            row=item['source'];data=arrays(row,j)
            path=root/(row['episode_id']+'.npz');np.savez_compressed(path,**data)
            row['archive']=e.pin(path);row['reset']=observation_summary({k:data[k][0] for k in ['agentview_rgb','eye_in_hand_rgb','joint_states','gripper_states']})
    cfg=dict(groups=groups,image_shape=[128,128,3],output=str(root/'output'))
    cfg['caps_per_process']=e.caps(cfg);e.durable_json(root/'config.json',cfg)


def worker(root,role):
    cfg=json.loads((root/'config.json').read_text());gate=e.Gate(cfg);ledger=e.Ledger(cfg['caps_per_process'],seconds=900)
    with human_only(root) as denied,gate.installed():
        if role=='primary':
            result=run.analyze_core(cfg,gate=gate,ledger=ledger)
            e.durable_json(root/'primary.json',dict(pid=os.getpid(),ledger=result['ledger']))
        else:
            raw=json.loads((root/'output/analysis.json').read_text());primary=json.loads((root/'primary.json').read_text())
            assert primary['pid']!=os.getpid();result=audit.audit_core(cfg,raw,gate=gate,ledger=ledger)
            e.durable_json(root/'audit.json',dict(**result,pid=os.getpid(),primary_pid=primary['pid']))
        assert denied==[] and gate.denials==[]
        print(json.dumps(dict(role=role,status=result['status'],pid=os.getpid())),flush=True)


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    root=Path(os.environ['KECRL_CF_REVIEW_HUMAN_ROOT']) if 'KECRL_CF_REVIEW_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('cf-review')/'human'
    with human_only(root):setup(root)
    for role in ['primary','audit']:
        with (root/f'{role}.log').open('x') as handle:
            r=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),role],cwd=e.ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(e.ROOT),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=handle,stderr=subprocess.STDOUT,timeout=900)
        assert r.returncode==0,(root/f'{role}.log').read_text()[-7000:]
    return root


def test_full28_84_streamed_frames_scalar_and_exact_tile_audit(full):
    cfg=json.loads((full/'config.json').read_text());a=json.loads((full/'audit.json').read_text())
    assert a['groups']==28 and a['archives']==84 and a['pid']!=a['primary_pid']
    assert a['status']=='passed_independent_readonly28_scalar_and_keyframe_audit'
    assert a['reset_frames_verified']==84 and a['contact_sheet_tiles_verified']>=28*3*2*5
    assert a['source_read_ledger']['caps']==cfg['caps_per_process']
    assert a['model_forwards']==a['native_steps']==a['optimizer_updates']==a['private_coordinates']==0
    assert len(list((full/'output/boards').glob('*.png')))==28


def test_selection_covers_all_losses_instead_of_a_seed_or_net_count():
    groups=e.selection(fake_rows());assert len(groups)==28 and sum(len(g['rows']) for g in groups)==84
    assert {g['seed'] for g in groups}==set(e.SEEDS[:2])
    for group in groups:
        assert not group['rows'][1]['source']['success'] and any(group['rows'][i]['source']['success'] for i in [0,2])
        assert len(group['times'])<=7 and all(0 in r['frames'] and r['source']['terminal_step'] in r['frames'] for r in group['rows'])


@pytest.mark.parametrize('operation',['hash','load','write'])
def test_only84_containers_admitted_and_always_read_only(operation,full):
    cfg=json.loads((full/'config.json').read_text());gate=e.Gate(cfg);admitted=cfg['groups'][0]['rows'][0]['source']['archive']['path']
    if operation=='write':
        with pytest.raises(ValueError),gate.operation(admitted,operation):pass
    else:
        with gate.operation(admitted,operation):pass
    for path in [full/'source.hdf5',full/'model.pt',full/'initial.pruned_init',full/'extra.npz']:
        with pytest.raises(ValueError),gate.operation(path,operation):raise AssertionError('unadmitted IO')


@pytest.mark.parametrize('case',['numeric_member','RGB_shape','private_member','fortran'])
def test_header_rejection_before_payload_decode(case,tmp_path):
    row=fake_rows()[0];data=arrays(row,0)
    if case=='numeric_member':data['actions']=data['actions'].astype(np.float64)
    elif case=='RGB_shape':data['agentview_rgb']=np.zeros((row['terminal_step']+1,1,1,3),np.uint8)
    elif case=='private_member':data['object_position']=np.zeros((1,3))
    else:data['actions']=np.asfortranarray(data['actions'])
    path=tmp_path/'bad.npz';np.savez_compressed(path,**data);row['archive']=e.pin(path)
    rr=dict(source=row,frames=[0,row['terminal_step']]);cfg=dict(groups=[dict(rows=[rr])],image_shape=[128,128,3]);gate=e.Gate(cfg)
    ledger=e.Ledger(e.caps(cfg))
    with gate.installed(),pytest.raises(ValueError):e.read_row(cfg,rr,gate,ledger)


def test_numpy_and_scalar_commands_and_states_on_invented_unequal_lengths():
    rows=fake_rows();c=arrays(rows[0],0);b=arrays(rows[20],1)
    checks=crosscheck(run.episode_stats(c),run.episode_stats(c,scalar=True))
    checks+=crosscheck(run.pair_stats(c,b,True),run.pair_stats(c,b,True,scalar=True))
    assert checks>50
    assert run.episode_stats(c)['first_positive_gripper_command']==1 and run.episode_stats(c)['first_negative_after_positive']==41


@pytest.mark.parametrize('key',['model_forwards','native_steps','checkpoint_reads','initial_bank_reads','HDF5_reads'])
def test_zero_budget_rejects_before_work(key):
    ledger=e.Ledger({key:0});seen=[]
    with pytest.raises(RuntimeError):ledger.call(key,seen.append,1)
    assert seen==[]


@pytest.mark.parametrize('kind',['model','forward','gradient','optimizer'])
def test_no_model_or_training_compute_permitted(kind):
    import torch
    module=torch.nn.Linear(1,1)
    with e.zero_compute(),pytest.raises(PermissionError):
        if kind=='model':torch.nn.Linear(1,1)
        elif kind=='forward':module(torch.ones(1,1))
        elif kind=='gradient':torch.autograd.grad(module.weight.sum(),module.weight)
        else:torch.optim.Adam(module.parameters())


def test_source_member_scalar_and_RGB_accounting():
    cfg=dict(groups=e.selection(fake_rows()),image_shape=[128,128,3]);b=e.caps(cfg)
    assert b['archives']==84 and b['headers']==672 and b['numeric_members']==504
    assert b['numeric_scalars']<=479556 and b['RGB_selected_frames']<=1176


if __name__=='__main__':worker(Path(sys.argv[1]),sys.argv[2])
