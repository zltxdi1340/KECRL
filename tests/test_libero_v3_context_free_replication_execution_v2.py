"""Invented HDF5, blank networks and a separate CPU audit; no research IO.

The fixture exercises the production training core at all 9,600 Adam updates.
Only this test worker accepts a small network. Research CLIs have no such flag.
"""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments import libero_v3_context_free_replication_execution_v2 as e
from experiments import run_libero_v3_context_free_replication_v2 as run
from experiments import audit_libero_v3_context_free_replication_v2 as audit
from experiments.libero_action_component_audit_execution import zero_update_guard
from src.algorithms import libero_bc_fomaml_context_free_v3 as algorithm
from src.algorithms import libero_bc_fomaml_v3 as fixed_adaptation
from test_libero_v3_source_abc_execution import TinyPolicy, tiny_validate, human_only, setup_human


class TinyConstantGenerator(nn.Module):
    def __init__(self, template, arm):
        super().__init__(); self.template=template; self.arm=arm
    def generator_route(self):return tuple((n,p) for n,p in self.named_parameters() if p.requires_grad)
    def validate_spi(self, spi):
        task=spi.parameter_binding['task_id']
        if type(task) is not int or task not in e.science.SOURCES:raise PermissionError('sealed task')
        return task
    def instantiate(self, spi):
        self.validate_spi(spi)
        return SimpleNamespace(policy=deepcopy(self.template))


def human_profile(cfg):
    spis=run.real_profile(cfg)['spis']  # Definitions, no weights or data reads.
    def factory(seed, public):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed); template=TinyPolicy()
        return {a:TinyConstantGenerator(deepcopy(template),a) for a in e.ARMS}
    def blank(seed, public):return factory(seed,public)[e.ARMS[0]].template
    sample=blank(e.SEEDS[0],None);P=sum(p.numel() for p in sample.parameters() if p.requires_grad)
    return dict(name='invented_constant_generator_only',policy_parameters=P,generator_parameters=P,
        factory=factory,blank_policy=blank,spis=spis,validate=tiny_validate)


def setup(root):
    setup_human(root)
    cfg=e.science.make_science();cfg.update(output=str(root/'output'),checkpoints=str(root/'checkpoints'),data_root=str(root/'input'))
    cfg['runtime']['training_and_cache_wall_seconds_max']=1200
    P=human_profile(cfg)['policy_parameters']
    cfg['budgets'].update(source_gradient_coordinates=4800*P,source_task_gradient_coordinates=2400*P,
        source_inner_coordinate_writes=1200*P,generator_optimizer_coordinate_writes=600*P,
        target_adaptation_coordinate_writes=9000*P)
    (root/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')


def worker(root,stage):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=json.loads((root/'config.json').read_text());inputs=json.loads((root/'inputs.json').read_text())
    with human_only(root) as denied:
        profile=human_profile(cfg);gate=e.PayloadGate(cfg,inputs,audit=stage=='audit')
        if stage=='train':
            algorithm.validate_policy=fixed_adaptation.validate_policy=tiny_validate
            ledger=e.BudgetLedger(cfg)
            manifest=json.loads((root/'manifest.json').read_text())
            with gate.installed():
                item=inputs['public_weights'];e.checked_pin(gate,ledger,'public_sha',item)
                with gate.operation(item['path'],'load'):public=ledger.call('public_load',torch.load,item['path'],weights_only=True)
                def loader(*args):return run.FeatureCache(*args,manifest=manifest)
                result=run.train_core(cfg,inputs,profile,public,gate=gate,ledger=ledger,
                    device=torch.device('cpu'),cache_factory=loader)
            e.durable_json(root/'primary-process.json',dict(pid=os.getpid(),status=result['status'],ledger=result['ledger'],
                original_research_payload_reads=0,original_research_payload_SHA=0,real_native_steps=0))
        else:
            primary=json.loads((root/'primary-process.json').read_text())
            assert primary['pid']!=os.getpid()
            raw=json.loads((root/'output/train/training.json').read_text())
            with gate.installed(),zero_update_guard():
                item=inputs['public_weights']
                with gate.operation(item['path'],'hash'):assert e.pin(item['path'])==item
                with gate.operation(item['path'],'load'):public=torch.load(item['path'],weights_only=True)
                result=audit.audit_training(cfg,raw,profile,public,gate=gate,expected_inputs=inputs)
            progress=json.loads((root/'output/train/progress.json').read_text())
            assert progress['status']=='update_completed' and progress['reserved_parameter_updates']==0
            assert progress['completed_update_records']==9600
            assert primary['ledger']==raw['ledger']
            rows=[dict(row,success=False) for row in e.science.episodes()]
            decision=e.science.decision(rows)
            assert decision['passed'] is False and decision['validation_authorized'] is False and decision['heldout_authorized'] is False
            e.durable_json(root/'audit.json',dict(**result,pid=os.getpid(),primary_pid=primary['pid'],
                original_research_payload_reads=0,original_research_payload_SHA=0,payload_events=gate.events,
                simulated_episode_count=len(rows),decision=decision))
        assert denied==[] and gate.denials==[]
        print(json.dumps(dict(stage=stage,status=result['status'],pid=os.getpid())),flush=True)


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    # Test-only reuse after assertion-only edits: a new CPU pytest process
    # independently rechecks every artifact. The research CLI has no reuse flag.
    if 'KECRL_REPLICATION_V2_EXEC_AUDITED_HUMAN_ROOT' in os.environ:
        root=Path(os.environ['KECRL_REPLICATION_V2_EXEC_AUDITED_HUMAN_ROOT']).resolve()
        assert root.is_relative_to(e.ROOT/'tmp') or root.is_relative_to(e.LOG)
        cfg=json.loads((root/'config.json').read_text());inputs=json.loads((root/'inputs.json').read_text())
        prior=json.loads((root/'audit.json').read_text());primary=json.loads((root/'primary-process.json').read_text())
        assert prior['status']==e.AUDIT_STATUS and prior['primary_pid']==primary['pid']!=os.getpid()
        assert Path(cfg['data_root'])==root/'input' and Path(cfg['checkpoints'])==root/'checkpoints' and Path(cfg['output'])==root/'output'
        assert all(Path(x['path']).is_relative_to(root/'input') for x in [*inputs['sources'].values(),inputs['public_weights']])
        raw=json.loads((root/'output/train/training.json').read_text());assert raw['profile']=='invented_constant_generator_only'
        with human_only(root) as denied:
            gate=e.PayloadGate(cfg,inputs,audit=True)
            with gate.installed(),zero_update_guard():
                item=inputs['public_weights']
                with gate.operation(item['path'],'hash'):assert e.pin(item['path'])==item
                with gate.operation(item['path'],'load'):public=torch.load(item['path'],weights_only=True)
                proof=audit.audit_training(cfg,raw,human_profile(cfg),public,gate=gate,expected_inputs=inputs)
            assert proof['status']==e.AUDIT_STATUS and denied==gate.denials==[]
        return root
    root=Path(os.environ['KECRL_REPLICATION_V2_EXEC_HUMAN_ROOT']) if 'KECRL_REPLICATION_V2_EXEC_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('replication-execution')/'human'
    with human_only(root):setup(root)
    for stage in ['train','audit']:
        with (root/f'{stage}.log').open('x') as handle:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),stage],cwd=e.ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(e.ROOT),
                    'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},
                stdout=handle,stderr=subprocess.STDOUT,timeout=1200)
        assert result.returncode==0,(root/f'{stage}.log').read_text()[-8000:]
    return root


def test_full_600_outer_9000_target_and_fresh_cpu_audit(full):
    value=json.loads((full/'audit.json').read_text());counts=value['actual_operations']
    assert value['status']==e.AUDIT_STATUS and value['pid']!=value['primary_pid']
    assert (counts['source_outer'],counts['source_data_gradients'],counts['source_inner'],counts['identity_pullbacks'],counts['target_updates'])==(600,4800,1200,2400,9000)
    assert value['identity_initializations_verified']==18
    assert value['source_checkpoint_count']==12 and value['target_checkpoint_count']==18
    assert value['new_checkpoint_reads']==30
    assert value['probe_query_reads']==value['gradients']==value['model_forwards']==value['optimizer_updates']==value['native_steps']==0
    assert counts['initial_reads']==counts['query_forward']==counts['sealed_role_reads']==0
    assert not any('vjp' in key for key in counts)
    assert value['simulated_episode_count']==360 and value['decision']['passed'] is False
    cfg=json.loads((full/'config.json').read_text());assert len(list(Path(cfg['checkpoints']).glob('*.pt')))==30


def test_complete_source_barrier_before_probe_hash_and_open(full):
    raw=json.loads((full/'output/train/training.json').read_text())
    for probe in [0,1]:
        events=[x for x in raw['events'] if x['probe']==probe]
        ix=next(i for i,x in enumerate(events) if x['event']=='cache_admitted' and x['task']==probe)
        assert sum(x['event']=='source50_complete' for x in events[:ix])==6
        assert len([x for x in events[ix:] if x['event']=='target500_complete'])==9
        assert not any(x['event']=='cache_admitted' and x['task']==probe and x['role']=='meta_query' for x in events)
    progress=json.loads((full/'output/train/progress.json').read_text())
    assert progress['completed_update_records']==9600 and progress['reserved_parameter_updates']==0


@pytest.mark.parametrize('probe',[0,1])
def test_support_denied_before_six_source_completions_even_before_file_hash(probe,tmp_path):
    cfg=e.science.make_science();inputs=dict(sources={str(probe):{'path':str(tmp_path/'never-created.hdf5')}},public_weights={'path':str(tmp_path/'never-created.pth')})
    gate=e.PayloadGate(cfg,inputs);access=e.FoldAccess(probe,[])
    with pytest.raises(PermissionError),gate.cache_scope(access,probe,'meta_support'):raise AssertionError('read/hash would occur')
    assert gate.events==[] and access.reads==set()
    with pytest.raises(ValueError),gate.operation(inputs['sources'][str(probe)]['path'],'hash'):raise AssertionError('hash would occur')
    for seed in e.SEEDS:
        for arm in e.ARMS[1:]:access.source_complete(seed,arm,50)
    with gate.cache_scope(access,probe,'meta_support'):
        with gate.operation(inputs['sources'][str(probe)]['path'],'hash'):pass
    with pytest.raises((ValueError,PermissionError)),gate.cache_scope(access,probe,'meta_support'):pass


@pytest.mark.parametrize('probe',[0,1])
def test_own_query_stays_sealed_after_all_nine_targets(probe):
    access=e.FoldAccess(probe,[])
    for seed in e.SEEDS:
        for arm in e.ARMS[1:]:access.source_complete(seed,arm,50)
    for seed in e.SEEDS:
        for arm in e.ARMS:access.target_complete(seed,arm,500)
    with pytest.raises(PermissionError):access.admit(probe,'meta_query')
    other=1-probe;e.FoldAccess(other,[]).admit(probe,'meta_query')


@pytest.mark.parametrize('task,role',[(2,'meta_support'),(6,'meta_query'),(5,'meta_support'),(8,'meta_query'),(9,'meta_support'),(3,'qualification'),(3,'source_initial_0_19')])
def test_sealed_partitions_never_admitted(task,role):
    with pytest.raises(PermissionError):e.FoldAccess(0,[]).admit(task,role)


@pytest.mark.parametrize('operation',['hash','load','write'])
def test_audit_source_and_initial_banks_denied_before_io(operation,tmp_path):
    cfg=e.science.make_science();inputs={'sources':{'0':{'path':str(tmp_path/'source.hdf5')}},'public_weights':{'path':str(tmp_path/'public.pth')}}
    gate=e.PayloadGate(cfg,inputs,audit=True)
    for path in [inputs['sources']['0']['path'],tmp_path/'source_initial.pruned_init',tmp_path/'private.npz']:
        with pytest.raises(ValueError),gate.operation(path,operation):raise AssertionError('IO would occur')


def test_constant_generator_state_rejects_context_or_other_keys():
    state={'template.weight':torch.ones(1)}
    assert e.policy_state(state)['weight'] is state['template.weight']
    for bad in [{},{**state,'context_to_action_head.weight':torch.ones(1)},{'weight':torch.ones(1)}]:
        with pytest.raises(ValueError):e.policy_state(bad)


@pytest.mark.parametrize('key',['source_outer','source_data_gradients','source_inner','identity_pullbacks','target_updates','identity_coordinates'])
def test_hard_caps_stop_before_excess_work(key):
    cfg=e.science.make_science();ledger=e.BudgetLedger(cfg);cap=ledger.caps[key]
    ledger.begin(key,cap);ledger.finish(key,cap)
    with pytest.raises(RuntimeError):ledger.begin(key)
    assert ledger.counts[key]=={'attempted':cap,'completed':cap}


def test_vjp_refused_before_any_autograd_or_gradient_counter(tmp_path):
    cfg=e.science.make_science();profile=human_profile(cfg);ledger=e.BudgetLedger(cfg)
    monitor=e.ComputeMonitor(ledger,profile,tmp_path/'progress.json')
    with monitor.installed(),monitor.scope('source',probe=0,seed=e.SEEDS[0],arm=e.ARMS[1],update=0):
        monitor.register(profile['blank_policy'](1,None));monitor.temp['task']=1
        parameters=monitor.temp['params']
        with pytest.raises(ValueError):torch.autograd.grad(tuple(parameters),parameters,grad_outputs=tuple(torch.ones_like(p) for p in parameters),create_graph=False,allow_unused=False)
    assert ledger.counts['source_data_gradients']=={'attempted':0,'completed':0}


@pytest.mark.parametrize('field',['attempted','completed'])
def test_cpu_audit_rejects_boolean_zero_in_operation_counters(field):
    cfg=e.science.make_science();value=e.BudgetLedger(cfg).snapshot()
    value['counts']['native_steps'][field]=False
    with pytest.raises(ValueError):audit.ledger_check(value,{k:0 for k in value['caps']},cfg,audit.Checks())


@pytest.mark.parametrize('condition',['missing_data_gradient','duplicate_identity','wrong_shape','wrong_task','unpulled_policy'])
def test_identity_requires_observed_two_gradients_and_exact_task(condition,tmp_path):
    cfg=e.science.make_science();profile=human_profile(cfg);ledger=e.BudgetLedger(cfg)
    monitor=e.ComputeMonitor(ledger,profile,tmp_path/'progress.json');spi=profile['spis'][1]
    with monitor.scope('source',probe=0,seed=e.SEEDS[0],arm=e.ARMS[2],update=0):
        monitor.register(profile['blank_policy'](1,None));monitor.temp['task']=1
        monitor.temp['calls']=1 if condition=='missing_data_gradient' else 2
        gradients=tuple(torch.ones_like(p) for p in monitor.temp['params'])
        if condition=='duplicate_identity':monitor.source_ids=[1]
        if condition=='wrong_shape':gradients=(torch.ones(9),*gradients[1:])
        if condition=='wrong_task':spi=profile['spis'][3]
        with pytest.raises(ValueError):
            if condition=='unpulled_policy':monitor.register(profile['blank_policy'](1,None))
            else:monitor.identity(spi,gradients)
    assert ledger.counts['identity_pullbacks']['completed']==0


@pytest.mark.parametrize('condition',['source_missing','target_initial','target_source','batch','barrier','trace','identity_count','query_forward','context_state'])
def test_independent_audit_rejects_mutated_receipts(condition,full):
    cfg=json.loads((full/'config.json').read_text());inputs=json.loads((full/'inputs.json').read_text())
    raw=json.loads((full/'output/train/training.json').read_text());profile=human_profile(cfg)
    if condition=='source_missing':raw['sources'].pop()
    elif condition=='target_initial':raw['targets'][0]['initial_hash']='0'*64
    elif condition=='target_source':raw['targets'][1]['source_checkpoint']=None
    elif condition=='batch':raw['targets'][0]['batch_plan'][0]['support'][0]+=1
    elif condition=='barrier':raw['events'][8],raw['events'][14]=raw['events'][14],raw['events'][8]
    elif condition=='trace':raw['autograd_trace'][2]['operation']='generator_vjp'
    elif condition=='identity_count':raw['ledger']['counts']['identity_pullbacks']['completed']-=1
    elif condition=='query_forward':raw['ledger']['counts']['query_forward']['completed']=1
    else:raw['sources'][0]['history'][0]['generator_vjp_calls']=1
    gate=e.PayloadGate(cfg,inputs,audit=True)
    with human_only(full),gate.installed(),zero_update_guard(),pytest.raises(ValueError):
        audit.audit_training(cfg,raw,profile,None,gate=gate,expected_inputs=inputs)


@pytest.mark.parametrize('condition',['frozen','Adam_step','zeroXYZ','initial_hash','parameter_route'])
def test_checkpoint_tensor_and_optimizer_corruption_fails_cpu_checks(condition,full):
    cfg=json.loads((full/'config.json').read_text());inputs=json.loads((full/'inputs.json').read_text())
    raw=json.loads((full/'output/train/training.json').read_text());row=raw['targets'][0];profile=human_profile(cfg)
    gate=e.PayloadGate(cfg,inputs,audit=True)
    with human_only(full),gate.installed():cp=e.load_checkpoint(row['checkpoint'],gate)
    if condition=='frozen':cp['state_dict']['visual_encoder.backbone.scale'].add_(1)
    elif condition=='Adam_step':cp['optimizer']['state'][0]['step'].add_(1)
    elif condition=='zeroXYZ':cp['state_dict']['fusion.0.weight'][:,-1].add_(1)
    elif condition=='initial_hash':cp['initial_hash']='0'*64
    else:cp['parameter_names'].append('visual_encoder.backbone.scale')
    model=profile['factory'](row['seed'],None)[row['arm']].instantiate(profile['spis'][row['probe']]).policy
    with zero_update_guard(),pytest.raises(ValueError):
        audit.checkpoint_check(cp,model,dict(probe=row['probe'],seed=row['seed'],arm=row['arm']),500,model,audit.Checks())


def test_durable_checkpoint_and_run_claim_refuse_overwrite(tmp_path):
    cfg=e.science.make_science();cfg.update(output=str(tmp_path/'output'),checkpoints=str(tmp_path/'checkpoints'))
    e.claim(cfg,{'path':'human-only','sha256':'0'*64})
    with pytest.raises(FileExistsError):e.claim(cfg,{'path':'human-only','sha256':'0'*64})
    path=tmp_path/'protected.json';e.durable_json(path,{'original':True})
    with pytest.raises(FileExistsError):e.durable_json(path,{'original':False})
    assert json.loads(path.read_text())=={'original':True}
    with pytest.raises(ValueError):e.durable_json(path,{'progress':'admitted'},replace=True)
    progress=tmp_path/'progress.json';e.durable_json(progress,{'status':'admitted'},replace=True)
    e.durable_json(progress,{'status':'completed'},replace=True)
    assert json.loads(progress.read_text())=={'status':'completed'}


def test_actual_blank_v3_source_updates_obey_new_identity_route(tmp_path):
    from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
    torch.set_num_threads(1)
    cfg=e.science.make_science();profile=run.real_profile(cfg);generators=profile['factory'](e.SEEDS[0],None)
    ledger=e.BudgetLedger(cfg);monitor=e.ComputeMonitor(ledger,profile,tmp_path/'progress.json')
    initial=run.initial_tensor_set(generators)
    assert len(set(initial['hashes'].values()))==1
    b=dict(agentview_features=torch.zeros(1,1,512,4,4),eye_in_hand_features=torch.zeros(1,1,512,4,4),
        joint_states=torch.zeros(1,1,7),gripper_states=torch.zeros(1,1,2),
        actions=torch.full((1,1,7),.1),valid_mask=torch.ones(1,1,dtype=torch.bool))
    with monitor.installed():
        for arm in e.ARMS[1:]:
            generator=generators[arm];before=e.frozen_hash(generator.template)
            monitor.hook_generator(generator);learner=algorithm.ContextFreeFirstOrderLearnerV3(generator,probe_task=0)
            original=learner.task_gradients
            def observed(task,arm,original=original):
                gradients,receipt=original(task,arm);monitor.identity(task.spi,gradients);return gradients,receipt
            learner.task_gradients=observed
            tasks=[LiberoBCMetaTask(profile['spis'][t],b,b) for t in [1,3,4,7]]
            with monitor.scope('source',probe=0,seed=e.SEEDS[0],arm=arm,update=0):
                monitor.optimizer_ids=tuple(id(p) for _,p in generator.generator_route())
                receipt=learner.step(tasks,arm)
            assert receipt['identity_pullbacks']==4 and receipt['generator_vjp_calls']==0
            assert before==e.frozen_hash(generator.template)
            assert all(p.grad is None for p in generator.template.visual_encoder.backbone.parameters())
    assert ledger.counts['source_outer']['completed']==2
    assert ledger.counts['source_data_gradients']['completed']==16
    assert ledger.counts['identity_pullbacks']['completed']==8
    assert ledger.counts['source_inner']['completed']==4
    assert e.tensor_hash(generators[e.ARMS[0]].state_dict())==initial['hashes'][e.ARMS[0]]


@pytest.mark.parametrize('path',['results/original.json','checkpoints/original.pt','datasets/source.hdf5','logs/another-phase/proof.json'])
def test_binding_preparation_refuses_to_hash_unadmitted_validation_path(path,monkeypatch):
    from experiments.execute_libero_v3_context_free_replication_v2 import validation_pins
    seen=[]
    monkeypatch.setattr(e,'pin',lambda p:seen.append(p))
    with pytest.raises(ValueError):validation_pins([e.ROOT/path])
    assert seen==[]


@pytest.mark.parametrize('path',['tmp/pytest-pruned/human/audit.json','results/original.json','checkpoints/original.pt'])
def test_binding_requires_durable_human_audit_before_hash(path,monkeypatch):
    from experiments.execute_libero_v3_context_free_replication_v2 import synthetic_audit
    seen=[];monkeypatch.setattr(e,'pin',lambda p:seen.append(p))
    with pytest.raises(ValueError):synthetic_audit({'path':str(e.ROOT/path),'sha256':'0'*64})
    assert seen==[]


def test_missing_durable_evidence_keeps_preflight_fail_closed(tmp_path,monkeypatch):
    monkeypatch.setattr(e,'LOG',tmp_path)
    proof={k:{'path':str(tmp_path/p),'sha256':'0'*64} for k,p in
        [('human_audit','human/audit.json'),('human_primary','human/output/train/training.json'),('human_config','human/config.json')]}
    with pytest.raises(FileNotFoundError):e.verify_synthetic_metadata(proof)


@pytest.mark.parametrize('key',['human_audit','human_primary','human_config'])
def test_synthetic_metadata_never_hashes_original_or_external_paths(key,monkeypatch):
    proof={'human_audit':{'path':str(e.LOG/'human/audit.json')},
        'human_primary':{'path':str(e.LOG/'human/output/train/training.json')},
        'human_config':{'path':str(e.LOG/'human/config.json')}}
    proof[key]['path']=str(e.ROOT/'results/original-research.json')
    seen=[];monkeypatch.setattr(e,'pin',lambda p:seen.append(p))
    with pytest.raises(ValueError):e.verify_synthetic_metadata(proof)
    assert seen==[]


def test_actual_new_seeds_reach_all_training_events_and_checkpoints(full):
    from experiments import libero_v3_context_free_abc_execution as old_execution
    from experiments import libero_v3_context_free_abc_protocol as old_science
    cfg=json.loads((full/'config.json').read_text())
    raw=json.loads((full/'output/train/training.json').read_text())
    assert cfg['seeds']==e.SEEDS==[2026112604,2026112605,2026112606]
    assert old_execution.SEEDS==old_science.SEEDS==[2026112301,2026112302,2026112303]
    for kind,arms,steps in [('sources',e.ARMS[1:],50),('targets',e.ARMS,500)]:
        assert [(r['probe'],r['seed'],r['arm']) for r in raw[kind]]==[(p,s,a) for p in [0,1] for s in e.SEEDS for a in arms]
        assert all(r['updates']==steps and str(r['seed']) in Path(r['checkpoint']['path']).name for r in raw[kind])
    assert {r['seed'] for r in raw['autograd_trace']}==set(e.SEEDS)
    report=json.loads((full/'audit.json').read_text())
    assert not report['decision']['historical_results_pooled']
    assert report['decision']['primary_cohort']=='final_new360_only'
    assert report['decision']['exploratory_after_known_failure']
    assert report['decision']['previous_two_failed_groups_preserved']
    for c in report['decision']['comparisons'].values():
        assert set(c['per_seed'])=={str(s) for s in e.SEEDS}


@pytest.mark.parametrize('seed',[2026112301,2026112607,2026112604.0,True])
def test_old_extra_or_untyped_seed_rejected_before_model_construction(seed,monkeypatch):
    profile=run.real_profile(e.science.make_science())
    monkeypatch.setattr(run,'make_context_free_abc',lambda *_a,**_k:pytest.fail('model construction must not occur'))
    monkeypatch.setattr(run,'make_visual_readout_policy_v3',lambda *_a,**_k:pytest.fail('encoder construction must not occur'))
    with pytest.raises(ValueError):profile['factory'](seed,None)
    with pytest.raises(ValueError):profile['blank_policy'](seed,None)


@pytest.mark.parametrize('seed',[2026112301,2026112607,2026112604.0,True])
def test_old_seed_rejected_before_any_compute_scope_or_counter(seed,tmp_path):
    cfg=e.science.make_science();ledger=e.BudgetLedger(cfg)
    monitor=e.ComputeMonitor(ledger,human_profile(cfg),tmp_path/'progress.json')
    with pytest.raises(ValueError),monitor.scope('source',probe=0,seed=seed,arm=e.ARMS[1],update=0):
        raise AssertionError('computation must not start')
    assert all(v=={'attempted':0,'completed':0} for v in ledger.counts.values())


@pytest.mark.parametrize('audit_mode',[False,True])
def test_old_seed_checkpoint_paths_denied_before_read_write_or_hash(audit_mode,tmp_path):
    cfg=e.science.make_science();cfg['checkpoints']=str(tmp_path/'new-checkpoints')
    inputs={'sources':{},'public_weights':{'path':str(tmp_path/'blank-public.pth')}}
    gate=e.PayloadGate(cfg,inputs,audit=audit_mode)
    old=Path(cfg['checkpoints'])/f'target-0-2026112301-{e.ARMS[0]}-last500.pt'
    for operation in ['load','write','hash']:
        with pytest.raises(ValueError),gate.operation(old,operation):
            raise AssertionError('original checkpoint IO must not occur')
    assert len(e.checkpoint_paths(cfg))==30
    assert all(any(str(seed) in p.name for seed in e.SEEDS) for p in e.checkpoint_paths(cfg))


def test_wrong_new_seed_cohort_refused_by_real_profile():
    cfg=e.science.make_science();cfg['seeds']=[2026112301,2026112302,2026112303]
    with pytest.raises(ValueError):run.real_profile(cfg)


if __name__=='__main__':worker(Path(sys.argv[1]),sys.argv[2])
