"""Full invented360 envelope, durable archive commits and fresh CPU audit."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments import libero_v3_outer200_evaluation as e
from experiments import run_libero_v3_outer200_eval as run
from experiments import audit_libero_v3_outer200_eval as audit
from experiments import execute_libero_v3_outer200_eval as execute
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_action_component_audit_execution import zero_update_guard
from test_libero_v3_source_abc_eval_recovery import human_only,small_shapes,TinyPolicy,tiny_validate,Adapter,initial


def profile():return dict(name='invented_context_free_eval_only',policy_parameters=7,blank_policy=lambda s,p:TinyPolicy(),validate=tiny_validate)


def setup(root):
    root.mkdir(parents=True,exist_ok=False)
    original=json.loads(e.science.CONFIG.read_text())
    cfg=dict(output=str(root/'output'),native_steps_max=109800,
        runtime=deepcopy(original['runtime']),initial_banks={str(t):dict(path=str(root/f'initial-{t}.pruned_init'),sha256='0'*64) for t in [0,1]})
    cfg['runtime']['closed_loop_wall_seconds_max']=1200
    targets=[]
    for probe in [0,1]:
        for seed in e.SEEDS:
            for arm in e.ARMS:
                model=TinyPolicy();state=model.state_dict();identity=dict(probe=probe,seed=seed,arm=arm)
                checksum=e.tensor_hash(state);frozen=e.frozen_hash(model);path=root/f'{probe}-{seed}-{arm}-last500.pt'
                torch.save(dict(identity=identity,updates=500,parameter_names=['head'],state_dict=state,
                    initial_hash=checksum,initial_frozen=frozen,final_hash=checksum),path)
                targets.append(dict(**identity,checkpoint=e.pin(path),updates=500,initial_hash=checksum,frozen=frozen,batch_hash='0'*64))
    e.durable_json(root/'config.json',cfg);e.durable_json(root/'lineage.json',dict(targets=targets,jobs=e.science.episodes()))


def worker(root,stage):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg=json.loads((root/'config.json').read_text());lineage=json.loads((root/'lineage.json').read_text())
    with human_only(root) as denied,small_shapes():
        gate=e.PayloadGate(cfg,lineage,audit=stage=='audit')
        if stage=='primary':
            e.claim(cfg,dict(path='human-only',sha256='0'*64));ledger=e.BudgetLedger(cfg)
            with gate.installed():result=run.run_core(cfg,lineage,profile(),gate=gate,ledger=ledger,device=torch.device('cpu'),initial_loader=initial,adapter_factory=Adapter)
            e.durable_json(root/'primary.json',dict(pid=os.getpid(),status=result['status'],ledger=result['ledger']))
        else:
            primary=json.loads((root/'primary.json').read_text());assert primary['pid']!=os.getpid()
            raw=json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
            with gate.installed(),zero_update_guard(),torch.no_grad():result=audit.audit_core(cfg,lineage,raw,gate=gate,expected_profile=profile()['name'],expected_parameters=7)
            journal=[json.loads(s) for s in (Path(cfg['output'])/'eval/episodes.jsonl').read_text().splitlines()]
            progress=json.loads((Path(cfg['output'])/'eval/progress.json').read_text())
            assert journal==raw['rows'] and primary['ledger']==raw['ledger']
            assert progress['completed_episodes']==360 and progress['pending_episode'] is None and progress['reserved_in_flight_native_steps']==0
            assert progress['completed_ledger']['counts']==raw['ledger']['counts']
            e.durable_json(root/'audit.json',dict(**result,pid=os.getpid(),primary_pid=primary['pid'],original_research_payload_reads=0,original_research_payload_SHA=0))
        assert denied==gate.denials==[]
        print(json.dumps(dict(stage=stage,status=result['status'],pid=os.getpid())),flush=True)


@pytest.fixture(scope='module')
def full(tmp_path_factory):
    root=Path(os.environ['KECRL_OUTER200_EVAL_HUMAN_ROOT']) if 'KECRL_OUTER200_EVAL_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('replication-eval')/'human'
    with human_only(root),small_shapes():setup(root)
    for stage in ['primary','audit']:
        with (root/f'{stage}.log').open('x') as handle:
            result=subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root),stage],cwd=e.ROOT,
                env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(e.ROOT),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
                stdout=handle,stderr=subprocess.STDOUT,timeout=1200)
        assert result.returncode==0,(root/f'{stage}.log').read_text()[-7000:]
    return root


def test_full_maximum_360_envelope_and_fresh_CPU_audit(full):
    a=json.loads((full/'audit.json').read_text());counts=a['actual_operations']
    assert a['pid']!=a['primary_pid']!=os.getpid()
    assert a['status']==e.AUDIT_STATUS and a['episodes']==360 and a['archive_reads']==360 and a['checkpoint_reads']==18
    assert counts['native_steps']==109800 and counts['policy_actions']==108000 and counts['stabilization_steps']==1800
    assert counts['models']==18 and counts['resets']==360 and counts['archive_writes']==360
    assert counts['optimizer_updates']==counts['backwards']==counts['hdf5_reads']==counts['sealed_role_reads']==0
    assert a['model_forwards']==a['gradients']==a['optimizer_updates']==a['native_steps']==a['initial_bank_reads']==0
    assert not a['decision']['passed'] and not a['decision']['validation_authorized'] and not a['decision']['heldout_authorized']
    assert len(list((full/'output/eval').glob('*.npz')))==360


@pytest.mark.parametrize('condition',['missing','duplicate','reorder','wrong_task','wrong_seed','wrong_initial','nonbool','bool_probe'])
def test_typed_coverage_rejects_malformed_gate(condition):
    rows=[dict(r,success=False) for r in e.science.episodes()]
    if condition=='missing':rows.pop()
    elif condition=='duplicate':rows[-1]=rows[0]
    elif condition=='reorder':rows[0],rows[1]=rows[1],rows[0]
    elif condition=='wrong_task':rows[0]['probe_task']=2
    elif condition=='wrong_seed':rows[0]['seed']+=1
    elif condition=='wrong_initial':rows[0]['initial_state_index']=20
    elif condition=='bool_probe':rows[0]['probe_task']=False
    else:rows[0]['success']=0
    with pytest.raises(ValueError):audit.independent_decision(rows)
    with pytest.raises(ValueError):e.science.decision(rows)


@pytest.mark.parametrize('condition',['net5','seed_regression','one_winning_seed','probe_regression','pass','exact6','probe_minus3'])
def test_exact_pre_registered_continuation_and_sealed_partitions(condition):
    rows=[dict(r,success=False) for r in e.science.episodes()]
    for row in rows:
        if row['arm']==e.ARMS[1]:
            row['success']=row['initial_state_index']<2
            if condition in ['net5','exact6']:row['success']=row['initial_state_index']<1
            if condition=='one_winning_seed':row['success']=row['seed']==e.SEEDS[0] and row['initial_state_index']<3
            if condition=='probe_regression':row['success']=row['probe_task']==1 and row['initial_state_index']<4
            if condition=='probe_minus3':row['success']=row['probe_task']==1 and row['initial_state_index']<3
        elif condition=='seed_regression':row['success']=row['seed']==e.SEEDS[0] and row['initial_state_index']<3
        elif condition=='probe_regression':row['success']=row['probe_task']==0 and row['initial_state_index']<2
        elif condition=='probe_minus3':row['success']=row['probe_task']==0 and row['initial_state_index']<1
    if condition=='net5':next(r for r in rows if r['success'])['success']=False
    result=audit.independent_decision(rows);assert result==e.science.decision(rows)
    assert result['passed'] is (condition in ['pass','exact6','probe_minus3'])
    assert not result['validation_authorized'] and not result['heldout_authorized'] and not result['active_SPT_accepted'] and not result['module_registered']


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
        lineage['jobs']=[j for j in lineage['jobs'] if j['probe_task']==0 and j['seed']==e.SEEDS[0] and j['initial_state_index']==0 and j['arm'] in e.ARMS[:2]]
        calls=[]
        class DifferentReset(Adapter):
            def reset(self,**kwargs):
                obs,info=super().reset(**kwargs);obs['eye_in_hand_rgb'][0,0,0]+=1;return obs,info
        def factory(task,states):
            calls.append(task);return Adapter(task,states) if len(calls)==1 else DifferentReset(task,states)
        gate=e.PayloadGate(cfg,lineage);ledger=e.BudgetLedger(cfg)
        with gate.installed(),pytest.raises(ValueError,match='strict zero tolerance'):
            run.run_core(cfg,lineage,profile(),gate=gate,ledger=ledger,device=torch.device('cpu'),initial_loader=initial,adapter_factory=factory)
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
    with pytest.raises(ValueError):e.verify_human(proof)
    assert seen==[]


def test_metadata_declares_actual_new18_without_checkpoint_or_initial_IO(tmp_path):
    from experiments import libero_v3_context_free_abc_evaluation as old
    with human_only(tmp_path) as denied:
        cfg,lineage,parent=e.metadata()
    assert denied==[]
    assert cfg['seeds']==[2026112701,2026112702,2026112703]
    assert old.SEEDS==[2026112301,2026112302,2026112303]
    assert len(parent['code_dependencies'])>=1155
    assert len(lineage['targets'])==18 and len(lineage['jobs'])==360
    assert lineage['training_audit_checks']==216451 and not lineage['historical_episode_reuse']
    assert lineage['source_checkpoint_endpoint']=='last200'
    assert lineage['training_recovery']==e.pin(e.train.RECOVERY)
    assert cfg['training_updates']==cfg['HDF5_reads']==cfg['probe_query_reads']==0
    for row in lineage['targets']:
        assert str(row['seed']) in Path(row['checkpoint']['path']).name
        assert row['updates']==500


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
    assert {row['seed'] for row in raw['rows']}=={2026112701,2026112702,2026112703}
    assert raw['decision']==independent['decision']
    assert independent['decision']['primary_cohort']=='new_outer200_360_only'
    assert independent['decision']['stage']=='context_free_outer200_source_development_ablation'
    assert independent['decision']['prior_failed_gates_preserved']
    assert not independent['decision']['historical_results_pooled']
    for c in independent['decision']['comparisons'].values():
        assert set(c['per_seed'])=={'2026112701','2026112702','2026112703'}


def test_binding_preparation_does_not_authorize_automatic_real_execution():
    value=e.authority()
    assert value['preparation_only'] is value['real_launch_requires_next_explicit_command'] is True
    assert value['updates']==value['HDF5_reads']==0
    assert not value['validation'] and not value['heldout'] and not value['qualification']
    assert execute.launch is launch


def test_method_and_caps_align_at_the_completed_training_stage(tmp_path):
    # The frozen prelaunch test requires absent training directories. Keep that
    # historical assertion untouched; this stage must reference a completed run.
    with human_only(tmp_path) as denied:
        original=e.science.make_science()
        e.science.assert_fixed_method(original)
        cfg,lineage,parent=e.metadata()
    assert denied==[]
    assert cfg['policy']==original['policy'] and cfg['runtime']==original['runtime']
    assert cfg['closed_loop']==original['closed_loop'] and cfg['continuation']==original['continuation']
    assert cfg['seeds']==list(e.science.SEEDS) and len(lineage['jobs'])==360
    assert cfg['training_binding']==e.pin(e.train.BINDING)
    assert lineage['training_audit_checks']==216451
    caps=e.caps(cfg)
    assert caps['native_steps']==360*(5+300)==109800
    assert caps['policy_actions']==108000 and caps['stabilization_steps']==1800
    assert caps['optimizer_updates']==caps['hdf5_reads']==caps['backwards']==0


@pytest.mark.parametrize('name',['progress.json','binding-console.log','primary.log'])
def test_dynamic_log_never_enters_sealed_validation(name,monkeypatch):
    monkeypatch.setattr(e,'pin',lambda *_:pytest.fail('unadmitted validation must be refused before hashing'))
    paths=[e.LOG/n for n in sorted(e.VALIDATION_NAMES)]
    paths[0]=e.LOG/name
    with pytest.raises(ValueError):e.validation_pins(paths)


if __name__=='__main__':worker(Path(sys.argv[1]),sys.argv[2])
