"""Four-arm production core on invented HDF5; CUDA and real payloads denied."""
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

from experiments import libero_v3_inner_horizon_execution as e
from experiments import run_libero_v3_inner_horizon as run
from experiments import audit_libero_v3_inner_horizon as audit
from experiments.libero_action_component_audit_execution import zero_update_guard
from src.algorithms import libero_bc_fomaml_v3 as target_learning
from test_libero_v3_source_abc_execution import TinyPolicy,tiny_validate,human_only,setup_human


class TinyConstantGenerator(nn.Module):
    def __init__(self,template,arm):
        super().__init__();self.template=template;self.arm=e.learning.BASE_ARMS[arm]
    def generator_route(self):return tuple((n,p) for n,p in self.named_parameters() if p.requires_grad)
    def validate_spi(self,spi):
        task=spi.parameter_binding['task_id']
        if type(task) is not int or task not in e.science.SOURCES:raise PermissionError('sealed SPI')
        return task
    def instantiate(self,spi):
        self.validate_spi(spi)
        return SimpleNamespace(policy=deepcopy(self.template))


def human_profile(cfg):
    spis=run.real_profile(cfg)['spis']
    def factory(seed,public):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);template=TinyPolicy()
        return {arm:TinyConstantGenerator(deepcopy(template),arm) for arm in e.ARMS}
    def blank(seed,public):return factory(seed,public)[e.ARMS[0]].template
    P=sum(p.numel() for p in blank(e.SEEDS[0],None).parameters() if p.requires_grad)
    return dict(name='invented_four_arm_only',policy_parameters=P,generator_parameters=P,
        factory=factory,blank_policy=blank,spis=spis,validate=tiny_validate)


def setup(root):
    setup_human(root)
    cfg=e.science.make_science()
    cfg.update(output=str(root/'output'),checkpoints=str(root/'checkpoints'),data_root=str(root/'input'))
    cfg['runtime']['training_and_cache_wall_seconds_max']=9000
    (root/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')


def worker(root,stage):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg=json.loads((root/'config.json').read_text());inputs=json.loads((root/'inputs.json').read_text())
    with human_only(root) as denied:
        profile=human_profile(cfg);gate=e.PayloadGate(cfg,inputs,audit=stage=='audit')
        if stage=='train':
            e.learning.validate_policy=target_learning.validate_policy=tiny_validate
            ledger=e.BudgetLedger(cfg,profile['policy_parameters'])
            manifest=json.loads((root/'manifest.json').read_text())
            with gate.installed():
                item=inputs['public_weights'];e.checked_pin(gate,ledger,'public_sha',item)
                with gate.operation(item['path'],'load'):public=ledger.call('public_load',torch.load,item['path'],weights_only=True)
                def loader(*args):return run.FeatureCache(*args,manifest=manifest)
                result=run.train_core(cfg,inputs,profile,public,gate=gate,ledger=ledger,
                    device=torch.device('cpu'),cache_factory=loader)
            e.durable_json(root/'primary-process.json',dict(pid=os.getpid(),training=e.pin(root/'output/train/training.json'),
                ledger=result['ledger'],research_payload_reads=0,research_payload_SHA=0,native_steps=0))
        else:
            prior=json.loads((root/'primary-process.json').read_text())
            assert prior['pid']!=os.getpid()
            raw=json.loads((root/'output/train/training.json').read_text())
            assert prior['training']==e.pin(root/'output/train/training.json')
            with gate.installed(),zero_update_guard():
                item=inputs['public_weights']
                with gate.operation(item['path'],'hash'):assert e.pin(item['path'])==item
                with gate.operation(item['path'],'load'):public=torch.load(item['path'],weights_only=True)
                result=audit.audit_training(cfg,raw,profile,public,gate=gate,expected_inputs=inputs)
            rows=[dict(row,success=False) for row in e.science.protocol.episodes()]
            decision=e.science.protocol.decision(rows)
            assert decision['passed'] is False and not decision['validation_authorized'] and not decision['heldout_authorized']
            e.durable_json(root/'audit.json',dict(**result,pid=os.getpid(),primary_pid=prior['pid'],
                original_research_payload_reads=0,original_research_payload_SHA=0,
                simulated_episode_count=len(rows),decision=decision))
        assert denied==[] and gate.denials==[]
        print(json.dumps(dict(stage=stage,status=result['status'],pid=os.getpid())),flush=True)


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    root=(Path(os.environ['KECRL_INNER_HORIZON_HUMAN_ROOT']) if 'KECRL_INNER_HORIZON_HUMAN_ROOT' in os.environ
          else tmp_path_factory.mktemp('four-arm')/'human')
    with human_only(root):setup(root)
    for stage in ['train','audit']:
        with (root/f'{stage}.log').open('x') as handle:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),stage],cwd=e.ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(e.ROOT),
                     'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
                stdout=handle,stderr=subprocess.STDOUT,timeout=9300)
        assert result.returncode==0,(root/f'{stage}.log').read_text()[-9000:]
    return root


def test_full_durable_four_arm_training_and_fresh_cpu_audit(full):
    value=json.loads((full/'audit.json').read_text());counts=value['actual_operations']
    assert value['status']==e.AUDIT_STATUS and value['pid']!=value['primary_pid']
    assert (counts['source_outer'],counts['source_data_gradients'],counts['source_inner'],counts['identity_pullbacks'],counts['target_updates'])==(3600,48000,28800,14400,12000)
    assert counts['telemetry_tasks']==14400 and counts['telemetry_updates']==3600
    assert counts['telemetry_inner_support']==33600 and counts['telemetry_norms']==24000
    assert value['update_journal_events']==31200 and value['source_telemetry_events']==3600
    assert (value['source_checkpoint_count'],value['target_checkpoint_count'],value['new_checkpoint_reads'])==(18,24,42)
    assert value['identity_initializations_verified']==24 and value['simulated_episode_count']==480
    assert value['decision']['passed'] is False
    assert all(value[k]==0 for k in ['original_HDF5_reads','original_initial_reads','model_forwards','gradients','optimizer_updates','native_steps'])


def test_all9_source_barrier_and_four_arm_pairing(full):
    raw=json.loads((full/'output/train/training.json').read_text())
    for p in (0,1):
        events=[r for r in raw['events'] if r['probe']==p]
        index=next(i for i,r in enumerate(events) if r['event']=='cache_admitted' and r['task']==p)
        assert sum(r['event']=='source200_complete' for r in events[:index])==9
        assert sum(r['event']=='target500_complete' for r in events[index:])==12
        assert not any(r['event']=='cache_admitted' and r['task']==p and r['role']=='meta_query' for r in events)
    for cohort in raw['initial_cohorts']:assert len(cohort['hashes'])==4 and len(set(cohort['hashes'].values()))==1
    for p in (0,1):
        for seed in e.SEEDS:
            for role in ['sources','targets']:
                rows=[r for r in raw[role] if r['probe']==p and r['seed']==seed]
                assert len({r['batch_hash'] for r in rows})==1
    by_arm={a:sum(x['data_gradient_calls'] for r in raw['sources'] if r['arm']==a for x in r['history']) for a in e.ARMS[1:]}
    assert list(by_arm.values())==[9600,28800,9600]


@pytest.mark.parametrize('probe',[0,1])
def test_probe_support_requires_all9_endpoints_and_probe_query_never_opens(probe):
    access=e.FoldAccess(probe,[])
    for role in ['meta_support','meta_query']:
        with pytest.raises(PermissionError):access.admit(probe,role)
    for seed in e.SEEDS:
        for arm in e.ARMS[1:]:access.source_complete(seed,arm,200)
    access.admit(probe,'meta_support')
    for seed in e.SEEDS:
        for arm in e.ARMS:access.target_complete(seed,arm,500)
    with pytest.raises(PermissionError):access.admit(probe,'meta_query')
    for task in [2,5,6,8,9,True]:
        with pytest.raises(PermissionError):access.admit(task,'meta_support')


@pytest.mark.parametrize('arm',e.ARMS[1:])
def test_k_telemetry_corruption_is_rejected(full,arm):
    raw=json.loads((full/'output/train/training.json').read_text())
    row=next(r for r in raw['sources'] if r['arm']==arm)
    history=deepcopy(row['history']);history[0]['telemetry']['tasks'][0]['inner'].pop()
    with pytest.raises(ValueError):audit.audit_telemetry(history,row['probe'],row['seed'],arm,audit.Checks())


def test_incomplete_durable_update_journal_is_rejected_without_editing_original(full,monkeypatch):
    cfg=json.loads((full/'config.json').read_text());raw=json.loads((full/'output/train/training.json').read_text())
    original=Path.read_text
    def read(path,*args,**kwargs):
        value=original(path,*args,**kwargs)
        return '\n'.join(value.splitlines()[:-1]) if path.name=='updates.jsonl' else value
    monkeypatch.setattr(Path,'read_text',read)
    with pytest.raises(ValueError):audit.audit_journals(cfg,raw)


def test_explicit_whitelist_ignores_parallel_additions_but_detects_listed_changes(tmp_path):
    (tmp_path/'experiments').mkdir();(tmp_path/'src').mkdir()
    main=tmp_path/'experiments/main.py';leaf=tmp_path/'src/leaf.py'
    main.write_text('from src.leaf import value\n');leaf.write_text('value=1\n')
    path=tmp_path/'whitelist.json'
    path.write_text(json.dumps(dict(version=1,phase='science',files=['experiments/main.py','src/leaf.py'])))
    before=e.science.dependency_pins(path,phase='science',root=tmp_path)
    (tmp_path/'src/crafter_parallel.py').write_text('invalid syntax ignored entirely')
    assert e.science.dependency_pins(path,phase='science',root=tmp_path)==before
    leaf.write_text('value=2\n')
    assert e.science.dependency_pins(path,phase='science',root=tmp_path)!=before
    path.write_text(json.dumps(dict(version=1,phase='science',files=['experiments/main.py'])))
    with pytest.raises(ValueError):e.science.dependency_pins(path,phase='science',root=tmp_path)


@pytest.mark.parametrize('path',['results/raw.json','docs/evidence/raw.json','../secret.py','/etc/passwd','datasets/value.hdf5'])
def test_payloads_and_escaping_paths_cannot_enter_allowlist(path):
    with pytest.raises(ValueError):e.science.admitted_path(path)


def test_final_science_changes_only_prospective_runtime_and_binding_metadata():
    cfg=e.science.make_science();prior=e.science.protocol.make_science()
    assert cfg['runtime']['training_and_cache_wall_seconds_max']==9000
    assert cfg['seeds']==[2026120101,2026120102,2026120103]
    for key in ['arms','source_optimizer','sampling','adaptation','closed_loop','continuation','budgets']:
        assert cfg[key]==prior[key]
    assert cfg['scientific_frozen'] is True and cfg['execution_authorized'] is False


def test_actual_compute_budget_refuses_next_call_before_execution():
    cfg=e.science.make_science();ledger=e.BudgetLedger(cfg,1)
    ledger.counts['source_data_gradients']=dict(attempted=48000,completed=48000)
    with pytest.raises(RuntimeError):ledger.call('source_data_gradients',lambda:pytest.fail('extra gradient ran'))
    for key in ['query_forward','initial_reads','native_steps','sealed_role_reads']:
        with pytest.raises(RuntimeError):ledger.begin(key)


@pytest.mark.parametrize('counts',[
    dict(tests=0,failures=0,errors=0,skipped=0),
    dict(tests=1,failures=1,errors=0,skipped=0),
    dict(tests=1,failures=0,errors=1,skipped=0),
    dict(tests=1,failures=0,errors=0,skipped=1),
])
def test_binding_rejects_empty_failed_or_skipped_junit(tmp_path,monkeypatch,counts):
    monkeypatch.setattr(e,'LOG',tmp_path)
    attrs=' '.join(f'{key}="{value}"' for key,value in counts.items())
    (tmp_path/'tests.xml').write_text('<testsuites><testsuite '+attrs+'/></testsuites>')
    items=[dict(path=str(tmp_path/name)) for name in ['tests.log','tests.xml','environment.log','verification.json','human-audit.json']]
    with pytest.raises(ValueError,match='all bound tests'):e.verify_validation(items)


def test_binding_gpu_busy_stops_before_claim_or_launch(tmp_path,monkeypatch):
    from experiments import execute_libero_v3_inner_horizon as execute
    from experiments import run_libero_source_internal_spt_spi_diagnostic_v2 as gpu
    monkeypatch.setattr(e,'preflight',lambda binding:(e.science.make_science(),{}))
    def occupied(*args):raise RuntimeError('occupied')
    monkeypatch.setattr(gpu,'idle_gpu',occupied)
    monkeypatch.setattr(execute,'launch',lambda *args,**kwargs:pytest.fail('launched on occupied GPU'))
    path=tmp_path/'never-started'
    with pytest.raises(RuntimeError,match='occupied'):execute.execute(e.BINDING,path)
    assert not path.exists()


def test_binding_runtime_rejects_cuda_mapping_drift(monkeypatch):
    monkeypatch.setattr(e.base,'runtime',lambda cfg:(torch.device('cuda:0'),{}))
    monkeypatch.setattr(torch.cuda,'_get_nvml_device_index',lambda index:1)
    with pytest.raises(ValueError,match='physical GPU0'):e.runtime(e.science.make_science())


def test_binding_initial_parameter_storage_alias_is_rejected():
    cohort=human_profile(e.science.make_science())['factory'](e.SEEDS[0],None)
    left=cohort[e.ARMS[1]].template.fusion[0].weight
    cohort[e.ARMS[2]].template.fusion[0].weight=nn.Parameter(left.detach())
    assert id(left)!=id(cohort[e.ARMS[2]].template.fusion[0].weight)
    with pytest.raises(ValueError,match='underlying parameter storage'):run.initial_tensor_set(cohort)


def test_binding_hdf_fields_and_t0_cannot_bypass_guard(tmp_path):
    import h5py
    path=tmp_path/'invented.hdf5'
    with human_only(tmp_path):
        with h5py.File(path,'w') as handle:
            handle.create_dataset('data/demo_0/actions',data=[[0.]*7]*3)
            handle.create_dataset('data/demo_0/obs/ee_states',data=[[0.]*6]*3)
        ledger=e.BudgetLedger(e.science.make_science(),1)
        with e.base.legacy.hdf_guard(path,'meta_support',ledger,[]):
            with h5py.File(path,'r') as handle:
                with pytest.raises(PermissionError):handle['data/demo_0/obs/ee_states']
                with pytest.raises(ValueError):handle['data/demo_0/actions'][0:1]
                with pytest.raises(PermissionError):handle['data/demo_30/actions']


if __name__=='__main__':worker(Path(sys.argv[1]).resolve(),sys.argv[2])
