"""Full invented480 envelope, durable archive commits and fresh CPU audit."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments import libero_v3_inner_horizon_evaluation as e
from experiments import run_libero_v3_inner_horizon_eval as run
from experiments import audit_libero_v3_inner_horizon_eval as audit
from experiments import execute_libero_v3_inner_horizon_eval as execute
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_action_component_audit_execution import zero_update_guard
from test_libero_v3_source_abc_eval_recovery import human_only,small_shapes,TinyPolicy,tiny_validate,Adapter,initial


def profile():return dict(name='invented_inner_horizon_eval_only',policy_parameters=7,blank_policy=lambda s,p:TinyPolicy(),validate=tiny_validate)


def setup(root):
    root.mkdir(parents=True,exist_ok=False)
    original=json.loads(e.science.CONFIG.read_text())
    cfg=dict(output=str(root/'output'),native_steps_max=146400,
        runtime=deepcopy(original['runtime']),initial_banks={str(t):dict(path=str(root/f'initial-{t}.pruned_init'),sha256='0'*64) for t in [0,1]})
    cfg['runtime']['closed_loop_wall_seconds_max']=4800
    import numpy as np
    for task in (0,1):
        path=root/f'initial-{task}.pruned_init'
        values=np.arange(50*92,dtype=np.float64).reshape(50,92)+task*10000;values[20:]=np.nan
        with path.open('xb') as handle:torch.save(values,handle,pickle_protocol=2)
        cfg['initial_banks'][str(task)]={**e.pin(path),'size_bytes':path.stat().st_size}
    targets=[]
    for probe in [0,1]:
        for seed in e.SEEDS:
            for arm in e.ARMS:
                model=TinyPolicy();state=model.state_dict();identity=dict(probe=probe,seed=seed,arm=arm)
                checksum=e.tensor_hash(state);frozen=e.frozen_hash(model);path=root/f'target-{probe}-{seed}-{arm}-last500.pt'
                torch.save(dict(identity=identity,updates=500,parameter_names=['head'],state_dict=state,
                    initial_hash=checksum,initial_frozen=frozen,final_hash=checksum),path)
                targets.append(dict(**identity,checkpoint=e.pin(path),updates=500,initial_hash=checksum,frozen=frozen,batch_hash='0'*64))
    e.durable_json(root/'config.json',cfg);e.durable_json(root/'lineage.json',dict(targets=targets,jobs=e.jobs()))


def initial_for(cfg,task):
    from src.environments.libero_initial_state_reader import inspect_initial_bank_header,load_initial_state_rows
    item=cfg['initial_banks'][str(task)]
    # The exact selective production reader, operating on invented containers.
    with active_gate.operation(item['path'],'load'):
        header=inspect_initial_bank_header(item['path'],item)
        return load_initial_state_rows(item['path'],{**item,'pickle_header_sha256':header['pickle_header_sha256']},
            list(range(20)),authorized_indices=list(range(20)))


def worker(root,stage):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
    with human_only(root) as denied,small_shapes():
        gate=e.PayloadGate(cfg,lineage,audit=stage=='audit')
        global active_gate
        active_gate=gate
        if stage=='primary':
            e.claim(cfg,dict(path='human-only',sha256='0'*64));ledger=e.BudgetLedger(cfg)
            with gate.installed():result=run.run_core(cfg,lineage,profile(),gate=gate,ledger=ledger,device=torch.device('cpu'),initial_loader=lambda task:initial_for(cfg,task),adapter_factory=Adapter)
            e.durable_json(root/'primary.json',dict(pid=os.getpid(),status=result['status'],ledger=result['ledger']))
        else:
            primary=json.loads((root/'primary.json').read_text());assert primary['pid']!=os.getpid()
            raw=json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
            with gate.installed(),zero_update_guard(),torch.no_grad():result=audit.audit_core(cfg,lineage,raw,gate=gate,expected_profile=profile()['name'],expected_parameters=7)
            journal=[json.loads(s) for s in (Path(cfg['output'])/'eval/episodes.jsonl').read_text().splitlines()]
            progress=json.loads((Path(cfg['output'])/'eval/progress.json').read_text())
            assert journal==raw['rows'] and primary['ledger']==raw['ledger']
            assert progress['completed_episodes']==480 and progress['pending_episode'] is None and progress['reserved_in_flight_native_steps']==0
            assert progress['completed_ledger']['counts']==raw['ledger']['counts']
            e.durable_json(root/'audit.json',dict(**result,pid=os.getpid(),primary_pid=primary['pid'],original_research_payload_reads=0,original_research_payload_SHA=0))
        assert denied==gate.denials==[]
        print(json.dumps(dict(stage=stage,status=result['status'],pid=os.getpid())),flush=True)


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    root=Path(os.environ['KECRL_INNER_HORIZON_EVAL_HUMAN_ROOT']) if 'KECRL_INNER_HORIZON_EVAL_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('replication-eval')/'human'
    with human_only(root),small_shapes():setup(root)
    for stage in ['primary','audit']:
        with (root/f'{stage}.log').open('x') as handle:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),stage],cwd=e.ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(e.ROOT),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
                stdout=handle,stderr=subprocess.STDOUT,timeout=5100)
        assert result.returncode==0,(root/f'{stage}.log').read_text()[-7000:]
    return root


def test_full_maximum_480_envelope_and_fresh_CPU_audit(full):
    a=json.loads((full/'audit.json').read_text());counts=a['actual_operations']
    assert a['pid']!=a['primary_pid']!=os.getpid()
    assert a['status']==e.AUDIT_STATUS and a['episodes']==480 and a['archive_reads']==480 and a['checkpoint_reads']==24
    assert counts['native_steps']==146400 and counts['policy_actions']==144000 and counts['stabilization_steps']==2400
    assert counts['models']==24 and counts['resets']==480 and counts['archive_writes']==480
    assert counts['optimizer_updates']==counts['backwards']==counts['hdf5_reads']==counts['sealed_role_reads']==0
    assert a['model_forwards']==a['gradients']==a['optimizer_updates']==a['native_steps']==a['initial_bank_reads']==0
    assert not a['decision']['passed'] and not a['decision']['validation_authorized'] and not a['decision']['heldout_authorized']
    assert len(list((full/'output/eval').glob('*.npz')))==480


@pytest.mark.parametrize('condition',['missing','duplicate','reorder','wrong_task','wrong_seed','wrong_initial','nonbool','bool_probe'])
def test_typed_coverage_rejects_malformed_gate(condition):
    rows=[dict(r,success=False) for r in e.jobs()]
    if condition=='missing':rows.pop()
    elif condition=='duplicate':rows[-1]=rows[0]
    elif condition=='reorder':rows[0],rows[1]=rows[1],rows[0]
    elif condition=='wrong_task':rows[0]['probe_task']=2
    elif condition=='wrong_seed':rows[0]['seed']+=1
    elif condition=='wrong_initial':rows[0]['initial_state_index']=20
    elif condition=='bool_probe':rows[0]['probe_task']=False
    else:rows[0]['success']=0
    with pytest.raises(ValueError):audit.independent_decision(rows)
    with pytest.raises(ValueError):e.decision(rows)


@pytest.mark.parametrize('condition',['net5','seed_regression','one_winning_seed','probe_regression','pass','exact6','probe_minus3'])
def test_exact_pre_registered_continuation_and_sealed_partitions(condition):
    rows=[dict(r,success=False) for r in e.jobs()]
    for row in rows:
        if row['arm']==e.B5:
            row['success']=row['initial_state_index']<2
            if condition in ['net5','exact6']:row['success']=row['initial_state_index']<1
            if condition=='one_winning_seed':row['success']=row['seed']==e.SEEDS[0] and row['initial_state_index']<3
            if condition=='probe_regression':row['success']=row['probe_task']==1 and row['initial_state_index']<4
            if condition=='probe_minus3':row['success']=row['probe_task']==1 and row['initial_state_index']<3
        elif condition=='seed_regression':row['success']=row['seed']==e.SEEDS[0] and row['initial_state_index']<3
        elif condition=='probe_regression':row['success']=row['probe_task']==0 and row['initial_state_index']<2
        elif condition=='probe_minus3':row['success']=row['probe_task']==0 and row['initial_state_index']<1
    if condition=='net5':next(r for r in rows if r['success'])['success']=False
    result=audit.independent_decision(rows);assert result==e.decision(rows)
    assert result['passed'] is (condition in ['pass','exact6','probe_minus3'])
    assert not result['validation_authorized'] and not result['heldout_authorized'] and not result['active_SPT_updated']


@pytest.mark.parametrize('audit_mode',[False,True])
@pytest.mark.parametrize('operation',['hash','load','write'])
def test_scope_rejects_source_HDF_public_weights_and_other_banks(audit_mode,operation,full):
    cfg=json.loads((full/'config.json').read_text());lineage=json.loads((full/'lineage.json').read_text());gate=e.PayloadGate(cfg,lineage,audit=audit_mode)
    for path in [full/'source.hdf5',full/'public.pth',full/'task2.pruned_init',full/'unexpected.npz']:
        with pytest.raises(ValueError),gate.operation(path,operation):raise AssertionError('forbidden IO')
    bank=cfg['initial_banks']['0']['path']
    if audit_mode or operation!='load':
        with pytest.raises(ValueError),gate.operation(bank,operation):pass
    else:
        with gate.operation(bank,operation):pass


@pytest.mark.parametrize('key',['native_steps','optimizer_updates','hdf5_reads','backwards','extra_render_calls'])
def test_hard_caps_precede_work(key):
    ledger=e.Ledger({key:0});seen=[]
    with pytest.raises(RuntimeError):ledger.call(key,seen.append,1)
    assert seen==[]


def test_overwrite_claim_archive_and_other_receipts_denied(full):
    cfg=json.loads((full/'config.json').read_text());lineage=json.loads((full/'lineage.json').read_text())
    with pytest.raises(FileExistsError):e.claim(cfg,dict(path='human-only',sha256='0'*64))
    row=json.loads((full/'output/eval/evaluation.json').read_text())['rows'][0];before=e.pin(row['archive']['path'])
    with pytest.raises(FileExistsError):e.save_archive(row['archive']['path'],{},e.PayloadGate(cfg,lineage))
    assert e.pin(row['archive']['path'])==before
    with pytest.raises(ValueError):e.durable_json(full/'completion.json',{},replace=True)


def test_reset_zero_tolerance_stops_before_candidate_policy_action(tmp_path):
    root=tmp_path/'reset'
    with human_only(root),small_shapes():
        setup(root);cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
        lineage['jobs']=[j for j in lineage['jobs'] if j['probe_task']==0 and j['seed']==e.SEEDS[0] and j['initial_state_index']==0 and j['arm'] in [e.A,e.B5]]
        calls=[]
        class DifferentReset(Adapter):
            def reset(self,**kwargs):
                obs,info=super().reset(**kwargs);obs['eye_in_hand_rgb'][0,0,0]+=1;return obs,info
        def factory(task,states):
            calls.append(task);return Adapter(task,states) if len(calls)==1 else DifferentReset(task,states)
        gate=e.PayloadGate(cfg,lineage);ledger=e.BudgetLedger(cfg)
        global active_gate
        active_gate=gate
        with gate.installed(),pytest.raises(ValueError,match='strict zero tolerance'):
            run.run_core(cfg,lineage,profile(),gate=gate,ledger=ledger,device=torch.device('cpu'),initial_loader=lambda task:initial_for(cfg,task),adapter_factory=factory)
        assert ledger.counts['native_steps']['completed']==310 and ledger.counts['policy_forward']['completed']==300
        progress=json.loads((Path(cfg['output'])/'eval/progress.json').read_text())
        assert progress['completed_episodes']==1 and progress['reserved_in_flight_native_steps']==305 and progress['pending_episode'] is not None


@pytest.mark.parametrize('condition',['coverage','checkpoint_reference','reset_reference','ledger','decision'])
def test_independent_audit_rejects_corrupt_receipts(condition,full):
    cfg=json.loads((full/'config.json').read_text());lineage=json.loads((full/'lineage.json').read_text())
    raw=json.loads((full/'output/eval/evaluation.json').read_text())
    if condition=='coverage':raw['rows'].pop()
    elif condition=='checkpoint_reference':raw['rows'][0]['checkpoint']=raw['rows'][-1]['checkpoint']
    elif condition=='reset_reference':raw['rows'][0]['reset']['observation_sha256']='0'*64
    elif condition=='ledger':raw['ledger']['counts']['native_steps']['completed']-=1
    else:raw['decision']['passed']=True
    with human_only(full),small_shapes(),e.PayloadGate(cfg,lineage,audit=True).installed() as gate,zero_update_guard(),torch.no_grad():
        with pytest.raises(ValueError):audit.audit_core(cfg,lineage,raw,gate=gate,expected_profile=profile()['name'],expected_parameters=7)


@pytest.mark.parametrize('path',['results/raw.json','checkpoints/model.pt','tmp/pytest/human/audit.json'])
def test_preparation_rejects_unadmitted_evidence_before_SHA(path,monkeypatch):
    seen=[];monkeypatch.setattr(e,'pin',lambda x:seen.append(x))
    with pytest.raises(ValueError):e.validation_pins([e.ROOT/path])
    proof={k:{'path':str(e.ROOT/path)} for k in ['human_primary','human_audit']}
    with pytest.raises(ValueError):e.validation_pins([p['path'] for p in proof.values()])
    assert seen==[]


def test_metadata_declares_new24_without_weight_or_initial_container_reads(tmp_path):
    with human_only(tmp_path) as denied:
        cfg,lineage,parent=e.metadata()
    assert denied==[] and cfg['seeds']==[2026120101,2026120102,2026120103]
    assert len(parent['code_dependencies'])==142
    assert len(lineage['targets'])==24 and len(lineage['jobs'])==480
    assert lineage['training_audit_checks']==776212 and not lineage['historical_episode_reuse']
    assert lineage['source_checkpoint_endpoint']=='last200'
    assert cfg['runtime']['closed_loop_wall_seconds_max']==4800
    for row in lineage['targets']:
        assert str(row['seed']) in Path(row['checkpoint']['path']).name and row['updates']==500


@pytest.mark.parametrize('condition',['target_old_seed','target_extra_seed','target_float_seed','old_checkpoint_name',
    'job_old_seed','job_bool_initial','job_twenty','wrong_episode_id','extra_bank'])
def test_payload_identity_drift_denied_before_any_file_access(condition,tmp_path):
    root=tmp_path/'identities'
    with human_only(root),small_shapes():
        setup(root)
        cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
        if condition=='target_old_seed':lineage['targets'][0]['seed']=2026112301
        elif condition=='target_extra_seed':lineage['targets'][0]['seed']=2026112607
        elif condition=='target_float_seed':lineage['targets'][0]['seed']=2026112701.0
        elif condition=='old_checkpoint_name':lineage['targets'][0]['checkpoint']['path']=str(root/f'0-2026112301-{e.ARMS[0]}-last500.pt')
        elif condition=='job_old_seed':lineage['jobs'][0]['seed']=2026112301
        elif condition=='job_bool_initial':lineage['jobs'][0]['initial_state_index']=False
        elif condition=='job_twenty':lineage['jobs'][0]['initial_state_index']=20
        elif condition=='wrong_episode_id':lineage['jobs'][0]['episode_id']='old-historical-episode'
        else:cfg['initial_banks']['2']={'path':str(root/'sealed.pruned_init')}
        with pytest.raises(ValueError):e.PayloadGate(cfg,lineage)


def test_new_seed_job_and_paired_gate_keys_remain_new_after_independent_audit(full):
    raw=json.loads((full/'output/eval/evaluation.json').read_text())
    independent=json.loads((full/'audit.json').read_text())
    assert {row['seed'] for row in raw['rows']}=={2026120101,2026120102,2026120103}
    assert raw['decision']==independent['decision']
    assert independent['decision']['horizon_descriptive']['control']==e.B1
    assert 'passed' not in independent['decision']['horizon_descriptive']
    assert set(independent['decision']['comparisons'])=={e.A,e.C}
    assert not independent['decision']['historical_results_pooled']
    for c in independent['decision']['comparisons'].values():
        assert set(c['per_seed'])=={'2026120101','2026120102','2026120103'}


def test_binding_preparation_does_not_authorize_automatic_real_execution():
    value=e.authority()
    assert value['preparation_only'] is value['real_launch_requires_next_explicit_command'] is True
    assert value['updates']==value['HDF5_reads']==0
    assert not value['validation'] and not value['heldout'] and not value['qualification']
    assert execute.launch is launch


def test_method_and_caps_align_at_the_completed_training_stage(tmp_path):
    with human_only(tmp_path) as denied:
        original=e.science.make_science();cfg,lineage,parent=e.metadata()
    assert denied==[] and cfg['policy']==original['policy']
    assert cfg['closed_loop']==original['closed_loop'] and cfg['continuation']==original['continuation']
    runtime=deepcopy(original['runtime']);runtime['closed_loop_wall_seconds_max']=4800
    assert cfg['runtime']==runtime
    assert cfg['seeds']==list(e.science.SEEDS) and len(lineage['jobs'])==480
    assert cfg['training_binding']==e.pin(e.train.BINDING)
    c=e.caps(cfg)
    assert c['native_steps']==480*305==146400 and c['policy_actions']==144000 and c['stabilization_steps']==2400
    assert c['optimizer_updates']==c['hdf5_reads']==c['backwards']==0


@pytest.mark.parametrize('name',['progress.json','binding-console.log','primary.log'])
def test_dynamic_log_never_enters_sealed_validation(name,monkeypatch):
    monkeypatch.setattr(e,'pin',lambda *_:pytest.fail('unadmitted validation must be refused before hashing'))
    paths=[e.LOG/n for n in sorted(e.VALIDATION_NAMES)]
    paths[0]=e.LOG/name
    with pytest.raises(ValueError):e.validation_pins(paths)


def test_k1_comparison_is_descriptive_and_cannot_veto_or_pass_the_gate():
    rows=[dict(job,success=(job['arm']==e.B1 or (job['arm']==e.B5 and job['initial_state_index']==0))) for job in e.jobs()]
    value=audit.independent_decision(rows)
    assert value==e.decision(rows) and value['passed']
    assert value['horizon_descriptive']['net']==6-120
    for row in rows:
        if row['arm']==e.C:row['success']=True
        if row['arm']==e.B1:row['success']=False
    value=audit.independent_decision(rows)
    assert value==e.decision(rows) and not value['passed']
    assert value['horizon_descriptive']['net']==6


def test_projection_never_numeric_decodes_losses_or_batch_indices(tmp_path,monkeypatch):
    from experiments import libero_inner_horizon_metadata_v1 as projection
    row=dict(probe=0,seed=e.SEEDS[0],arm=e.A,updates=500,
        checkpoint=dict(path='invented.pt',sha256='1'*64),initial_hash='2'*64,frozen='3'*64,batch_hash='4'*64,
        losses=[98765.432109]*10,batch_plan=[{'support':[99999999]}])
    path=tmp_path/'training.json'
    path.write_text(json.dumps(dict(sources=[{'numeric_payload':[123456789]}],targets=[row],tail=[87654321])))
    base=projection.json.JSONDecoder;decoded=[]
    class Tracked(base):
        def raw_decode(self,text,index=0):
            value,end=super().raw_decode(text,index)
            if type(value) in (int,float):decoded.append(value)
            return value,end
    monkeypatch.setattr(projection.json,'JSONDecoder',Tracked)
    result=projection.project_targets(path,e.pin(path))
    assert result==[{key:row[key] for key in projection.FIELDS}]
    assert decoded==[0,e.SEEDS[0],500]


def test_projection_checksum_rejects_before_decoding(tmp_path,monkeypatch):
    from experiments import libero_inner_horizon_metadata_v1 as projection
    path=tmp_path/'training.json';path.write_text('{"targets":[]}');item=e.pin(path)
    path.write_text('{"targets":[],"changed":1}')
    monkeypatch.setattr(projection.json,'JSONDecoder',lambda:pytest.fail('decoded unauthenticated JSON'))
    with pytest.raises(ValueError,match='SHA'):projection.project_targets(path,item)


def test_changed_checkpoint_reference_in_training_summary_is_rejected(tmp_path,monkeypatch):
    original=Path.read_text
    data=json.loads(e.TRAIN_EVIDENCE.read_text())
    data['checkpoints'][-1]['sha256']='f'*64
    def read(path,*args,**kwargs):
        return json.dumps(data) if path==e.TRAIN_EVIDENCE else original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',read)
    with human_only(tmp_path) as denied:
        with pytest.raises(ValueError,match='authenticated training metadata'):e.metadata()
    assert denied==[]


def test_real_or_unrelated_human_evidence_pointer_rejected_before_hash(monkeypatch):
    proof={key:dict(path=str(e.ROOT/'results/never-read-real-training.json')) for key in
        ['human_primary','human_config','human_lineage','human_process','human_audit']}
    monkeypatch.setattr(e,'pin',lambda *_:pytest.fail('unadmitted metadata was hashed'))
    with pytest.raises(ValueError,match='current invented'):e.verify_human_evidence(proof)


def test_current_human_validation_references_and_audit_are_consistent(tmp_path,monkeypatch):
    # Unit fixture for the metadata reference validator. The complete fresh
    # process/480-archive flow is exercised separately by the full fixture.
    monkeypatch.setattr(e,'LOG',tmp_path)
    root=tmp_path/'human';(root/'output/eval').mkdir(parents=True)
    rows=[dict(job,success=False) for job in e.jobs()];outcome=e.decision(rows)
    values={
        'human_primary':(root/'output/eval/evaluation.json',dict(rows=rows,profile='invented_inner_horizon_eval_only',ledger={},decision=outcome)),
        'human_config':(root/'config.json',dict(output=str(root/'output'),native_steps_max=146400)),
        'human_lineage':(root/'lineage.json',dict(jobs=e.jobs(),targets=[dict(checkpoint=dict(path=str(root/f'invented-{i}.pt'))) for i in range(24)])),
        'human_process':(root/'primary.json',dict(pid=111,ledger={})),
        'human_audit':(tmp_path/'human-audit.json',dict(pid=222,primary_pid=111,decision=outcome))}
    for path,value in values.values():path.write_text(json.dumps(value))
    proof={key:e.pin(path) for key,(path,_) in values.items()}
    e.verify_human_evidence(proof)


if __name__=='__main__':worker(Path(sys.argv[1]),sys.argv[2])
