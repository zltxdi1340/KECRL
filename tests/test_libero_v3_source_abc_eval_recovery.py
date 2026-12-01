"""Invented99+261 lineage and full maximum envelope; no research payloads."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import builtins
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch import nn

from experiments import libero_v3_source_abc_eval_recovery as r
from experiments import run_libero_v3_source_abc_eval_recovery as run
from experiments import audit_libero_v3_source_abc_eval_recovery as audit
from experiments import audit_libero_flip_replay as flip_audit
from experiments.libero_action_component_audit_execution import zero_update_guard


@contextmanager
def human_only(root):
    saved = builtins.open, io.open
    denied = []
    def wrapper(opener):
        def opened(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                p = Path(os.fsdecode(path)).resolve()
                if p.suffix.lower() in ['.pt','.pth','.h5','.hdf5','.npz','.npy','.pruned_init'] and not p.is_relative_to(root.resolve()):
                    denied.append(str(p)); raise PermissionError('research payload forbidden in human fixture')
            return opener(path, *args, **kwargs)
        return opened
    builtins.open, io.open = wrapper(saved[0]), wrapper(saved[1])
    try: yield denied
    finally: builtins.open, io.open = saved


@contextmanager
def small_shapes():
    shapes = dict(agentview_rgb=(2,2,3), eye_in_hand_rgb=(2,2,3), joint_states=(7,), gripper_states=(2,))
    old = r.parent.base.SHAPES, flip_audit.p.SHAPES
    r.parent.base.SHAPES = shapes; flip_audit.p.SHAPES = shapes
    try: yield
    finally: r.parent.base.SHAPES, flip_audit.p.SHAPES = old


def observation(task, index):
    return dict(agentview_rgb=np.full((2,2,3),task+index,np.uint8),
        eye_in_hand_rgb=np.full((2,2,3),index,np.uint8),
        joint_states=np.full(7,task+index/100,np.float32), gripper_states=np.zeros(2,np.float32))


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__(); self.frozen = nn.Parameter(torch.ones(1),requires_grad=False)
        self.head = nn.Parameter(torch.zeros(7)); self.compute_guard = None
    def forward_window_step(self, agent, hand, joint, gripper):
        for value in [agent,hand]:
            self.compute_guard('frozen_encoder', lambda x:x, value)
            self.compute_guard('spatial_readout', lambda x:x, value)
        return self.head.unsqueeze(0).tanh(), None, 1


def tiny_validate(model):
    assert not model.frozen.requires_grad and model.frozen.grad is None and model.head.grad is None
    return tuple((name,p) for name,p in model.named_parameters() if p.requires_grad)


def profile():
    return dict(name='invented_recovery_only', policy_parameters=7,
        blank_policy=lambda _seed,_public:TinyPolicy(), validate=tiny_validate)


class Native:
    def __init__(self): self.calls=0
    def step(self, action): self.calls+=1


class Adapter:
    def __init__(self,task,states): self.task=task; self.environment=Native()
    def reset(self,*,initial_state_index):
        self.index=initial_state_index;self.steps=0
        for _ in range(5): self.environment.step(np.zeros(7,np.float32))
        return observation(self.task,self.index),dict(step_count=0,success=False)
    def step(self,action):
        self.environment.step(action); self.steps+=1
        return observation(self.task,self.index),0.,False,self.steps==300,dict(step_count=self.steps,success=False)
    def close(self): pass


def initial(_task):
    return np.arange(20)[:,None],dict(numeric_rows_decoded=list(range(20)),
        skipped_rows_numerically_decoded=[],used_pickle_or_torch_deserialization=False)


def setup(root):
    root.mkdir(parents=True,exist_ok=False); old=root/'old';old.mkdir()
    cfg=dict(output=str(root/'recovery'),new_native_steps_max=79605,
        runtime=dict(closed_loop_wall_seconds_max=1200,RSS_limit_bytes=8*1024**3,CUDA_allocated_limit_bytes=8*1024**3),
        initial_banks={str(t):dict(path=str(root/f'initial-{t}.pruned_init'),sha256='0'*64) for t in [0,1]})
    targets=[]
    for probe in [0,1]:
        for seed in r.parent.SEEDS:
            for arm in r.parent.ARMS:
                model=TinyPolicy();identity=dict(probe=probe,seed=seed,arm=arm)
                state=r.parent.tensor_hash(model.state_dict()); frozen=r.parent.frozen_hash(model)
                path=root/f'{probe}-{seed}-{arm}-last500.pt'
                torch.save(dict(identity=identity,updates=500,parameter_names=['head'],state_dict=model.state_dict(),
                    final_hash=state,initial_frozen=frozen),path)
                targets.append(dict(**identity,checkpoint=r.pin(path),state_sha256=state,frozen_sha256=frozen))
    rows=[];target_lookup={(x['probe'],x['seed'],x['arm']):x['checkpoint'] for x in targets}
    for job in r.parent.science.episodes()[:99]:
        obs=observation(job['probe_task'],job['initial_state_index']);summary=r.parent.base.observation_summary(obs)
        arrays={key:np.repeat(value[None],301,axis=0) for key,value in obs.items()}
        arrays.update(actions=np.zeros((300,7),np.float32),rewards=np.zeros(300,np.float64),
            terminated=np.zeros(300,bool),truncated=np.array([False]*299+[True],bool))
        path=old/(job['episode_id']+'.npz');np.savez_compressed(path,**arrays)
        rows.append(dict(**job,success=False,terminal_step=300,reset=summary,terminal=summary,
            observation_sequence_sha256=r.parent.json_hash([summary]*301),archive=r.pin(path),
            checkpoint=target_lookup[(job['probe_task'],job['seed'],job['arm'])],reset_zero_steps=5))
    lineage=dict(historical_rows=rows,pending_jobs=r.partition(r.parent.science.episodes(),rows),targets=targets)
    r.durable_json(root/'config.json',cfg);r.durable_json(root/'lineage.json',lineage)


def worker(root,stage):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
    with human_only(root) as denied, small_shapes():
        if stage=='primary':
            r.claim(cfg,dict(path='human_only_no_production_binding',sha256='0'*64))
            gate=r.PayloadGate(cfg,lineage,'primary');ledger=r.BudgetLedger(cfg,lineage)
            with gate.installed():
                result=run.run_core(cfg,lineage,profile(),gate=gate,ledger=ledger,device=torch.device('cpu'),
                    initial_loader=initial,adapter_factory=Adapter)
            r.durable_json(root/'primary.json',dict(pid=os.getpid(),episodes=len(result['rows']),ledger=result['ledger']))
        else:
            raw=json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
            gate=r.PayloadGate(cfg,lineage,'audit')
            with gate.installed(),zero_update_guard(),torch.no_grad():
                result=audit.audit_core(cfg,lineage,raw,gate=gate,expected_profile=profile()['name'],expected_parameters=7)
            r.durable_json(root/'audit.json',dict(**result,pid=os.getpid(),original_research_payload_reads=0))
        assert not denied
    print(json.dumps(dict(stage=stage,pid=os.getpid(),status='human_passed')),flush=True)


@pytest.fixture(scope='module')
def complete(tmp_path_factory):
    root=Path(os.environ['KECRL_RECOVERY_HUMAN_ROOT']) if 'KECRL_RECOVERY_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('recovery')/'human'
    with human_only(root),small_shapes(): setup(root)
    for stage in ['primary','audit']:
        with (root/(stage+'.log')).open('x') as handle:
            process=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),stage],cwd=r.ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(r.ROOT),'OMP_NUM_THREADS':'1',
                    'MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},stdout=handle,stderr=subprocess.STDOUT,timeout=1200)
        assert process.returncode==0,(root/(stage+'.log')).read_text()[-6000:]
    return root


def test_complete_maximum_budget_and_fresh_cpu_audit(complete):
    root=complete;primary=json.loads((root/'primary.json').read_text());proof=json.loads((root/'audit.json').read_text())
    assert primary['pid']!=proof['pid']!=os.getpid()
    assert proof['merged_episodes']==360 and proof['historical_read_only_episodes']==99 and proof['new_episodes']==261
    assert proof['actual_new_operations']['native_steps']==79605
    assert proof['actual_new_operations']['stabilization_steps']==1305
    assert proof['actual_new_operations']['checkpoint_load']==14
    assert proof['merged_retained_native_steps']==109800
    assert proof['CPU_audit_operations']['counts']['checkpoint_load']==dict(attempted=18,completed=18)
    assert not proof['decision']['passed'] and not proof['validation_authorized'] and not proof['heldout_authorized']
    cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
    assert all(r.pin(row['archive']['path'])==row['archive'] for row in lineage['historical_rows'])
    progress=json.loads((Path(cfg['output'])/'eval/progress.json').read_text())
    assert progress['completed_episodes']==261 and progress['pending_episode'] is None and progress['reserved_in_flight_native_steps']==0
    assert progress['completed_ledger']['counts']==primary['ledger']['counts']


@pytest.mark.parametrize('condition',['missing','duplicate','overlap','reordered','wrong_task','wrong_seed','wrong_initial','nonbool'])
def test_incomplete_or_malformed_merge_rejects_gate(condition,complete):
    lineage=json.loads((complete/'lineage.json').read_text())
    cfg=json.loads((complete/'config.json').read_text());raw=json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
    rows=deepcopy(raw['rows'])
    if condition=='missing': rows.pop()
    elif condition=='duplicate': rows[-1]=rows[0]
    elif condition=='overlap': rows[0]=lineage['historical_rows'][0]
    elif condition=='reordered': rows[0],rows[1]=rows[1],rows[0]
    elif condition=='wrong_task': rows[0]['probe_task']=2
    elif condition=='wrong_seed': rows[0]['seed']+=100
    elif condition=='wrong_initial': rows[0]['initial_state_index']=20
    else: rows[0]['success']=1
    with pytest.raises(ValueError): r.merge_rows(lineage['historical_rows'],rows,r.parent.science.episodes())


@pytest.mark.parametrize('mode',['primary','audit'])
@pytest.mark.parametrize('operation',['write','load','hash'])
def test_payload_partition_and_historical_read_only(mode,operation,complete):
    cfg=json.loads((complete/'config.json').read_text());lineage=json.loads((complete/'lineage.json').read_text())
    gate=r.PayloadGate(cfg,lineage,mode)
    historical=lineage['historical_rows'][0]['archive']['path']
    permitted=operation=='hash' or (mode=='audit' and operation=='load')
    if permitted:
        with gate.operation(historical,operation): pass
    else:
        with pytest.raises(ValueError),gate.operation(historical,operation): pass
    for path in [complete/'source.hdf5',complete/'task2.pruned_init',complete/'old/bad.npz']:
        with pytest.raises(ValueError),gate.operation(path,operation): pass


@pytest.mark.parametrize('key',['native_steps','optimizer_updates','hdf5_reads','extra_render_calls'])
def test_hard_budget_admission_precedes_work(key):
    ledger=r.Ledger({key:0});calls=[]
    with pytest.raises(RuntimeError): ledger.call(key,calls.append,1)
    assert calls==[]


def test_retry_claim_and_archive_overwrite_rejected(complete):
    cfg=json.loads((complete/'config.json').read_text());lineage=json.loads((complete/'lineage.json').read_text())
    with pytest.raises(FileExistsError): r.claim(cfg,dict(path='human_only_no_production_binding',sha256='0'*64))
    gate=r.PayloadGate(cfg,lineage,'primary')
    job=lineage['pending_jobs'][0];path=Path(cfg['output'])/'eval'/(job['episode_id']+'.npz');before=r.pin(path)
    with pytest.raises(FileExistsError): r.save_archive(path,{},gate)
    assert r.pin(path)==before


def test_even_passing_source_gate_does_not_unlock_sealed_partitions():
    rows=[dict(**job,success=job['arm']=='B_fomaml' and job['initial_state_index']<2)
        for job in r.parent.science.episodes()]
    decision=r.parent.science.decision(rows)
    assert decision==audit.independent_decision(rows)
    assert decision['passed'] and decision['totals']['B_fomaml']==12
    assert not decision['validation_authorized'] and not decision['heldout_authorized']
    assert not decision['active_SPT_accepted'] and not decision['module_registered']


def test_progress_replacement_does_not_allow_replacing_other_receipts(tmp_path):
    with pytest.raises(ValueError): r.durable_json(tmp_path/'completion.json',{},replace=True)
    assert not (tmp_path/'completion.json').exists()


@pytest.mark.parametrize('kind',['historical_row','new_ledger','decision','frozen_hash'])
def test_audit_rejects_tampered_provenance_before_admission(kind,complete):
    cfg=json.loads((complete/'config.json').read_text());lineage=json.loads((complete/'lineage.json').read_text())
    raw=json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
    if kind=='historical_row': raw['historical_rows'][0]['terminal_step']=299
    elif kind=='new_ledger': raw['ledger']['counts']['native_steps']['completed']-=1
    elif kind=='decision': raw['decision']['passed']=True
    else: lineage['targets'][0]['frozen_sha256']='0'*64
    gate=r.PayloadGate(cfg,lineage,'audit')
    with human_only(complete),small_shapes(),gate.installed(),zero_update_guard(),torch.no_grad():
        with pytest.raises(ValueError): audit.audit_core(cfg,lineage,raw,gate=gate,expected_profile=profile()['name'],expected_parameters=7)


def test_reset_zero_tolerance_stops_before_policy_action(tmp_path):
    with human_only(tmp_path),small_shapes():
        root=tmp_path/'reset';setup(root)
        cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
        class WrongReset(Adapter):
            def reset(self,**kwargs):
                obs,info=super().reset(**kwargs);obs['eye_in_hand_rgb'][0,0,0]+=1;return obs,info
        gate=r.PayloadGate(cfg,lineage,'primary');ledger=r.BudgetLedger(cfg,lineage)
        with gate.installed(),pytest.raises(ValueError,match='zero tolerance'):
            run.run_core(cfg,lineage,profile(),gate=gate,ledger=ledger,device=torch.device('cpu'),initial_loader=initial,adapter_factory=WrongReset)
        assert ledger.counts['native_steps']==dict(attempted=5,completed=5)
        assert ledger.counts['policy_forward']==dict(attempted=0,completed=0)
        assert not (Path(cfg['output'])/'eval/evaluation.json').exists()
        progress=json.loads((Path(cfg['output'])/'eval/progress.json').read_text())
        assert progress['reserved_in_flight_native_steps']==305 and progress['completed_episodes']==0


if __name__=='__main__': worker(Path(sys.argv[1]),sys.argv[2])
