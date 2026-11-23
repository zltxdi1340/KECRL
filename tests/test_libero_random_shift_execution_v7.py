"""Full invented6x500/44 handoffs and an independent audit process.

Tiny networks, generated pixels, mock simulator/initial rows only. No original
public weights, source HDF5/RGB, checkpoint or simulator is opened.
"""
from copy import deepcopy
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pytest
import torch
from experiments import libero_random_shift_execution_v7 as p
from experiments import run_libero_random_shift_v7 as runner
from experiments import audit_libero_random_shift_v7 as audit
from experiments import execute_libero_random_shift_v7 as driver
from test_libero_window_focus_execution_v6 import HumanPolicy,Adapter,entropy
from test_libero_postgrasp_temporal_control import fixture as source_fixture

torch.set_num_threads(1)


def remote_audit(queue,cfg,training,evaluation,frozen):
    try:
        def factory(seed,arm):
            m=HumanPolicy(seed,arm);m.visual_encoder.backbone.load_state_dict(frozen);return m
        proof=audit.audit_training(dict(training_wall_seconds_max=600),training,
            checkpoint_loader=lambda item:torch.load(item['path'],weights_only=True),initial_factory=factory)
        result=audit.audit_evaluation(cfg,'handoff',evaluation,source_loader=audit.independent_prefix,training=training)
        queue.put(dict(ok=True,training=proof,evaluation=result))
    except BaseException as error:queue.put(dict(ok=False,error=repr(error)))


def test_complete_invented_3000_updates_44_endpoints_independent_process_and_stop(tmp_path,monkeypatch):
    generator=torch.Generator().manual_seed(92);items=[]
    for i in range(3):
        items.append(dict(agentview_rgb=torch.randint(256,(10,3,128,128),generator=generator,dtype=torch.uint8),
            eye_in_hand_rgb=torch.randint(256,(10,3,128,128),generator=generator,dtype=torch.uint8),joint_states=torch.randn(10,7,generator=generator),
            gripper_states=torch.randn(10,2,generator=generator),actions=torch.randn(10,7,generator=generator).tanh(),valid_mask=torch.ones(10,dtype=torch.bool),
            demonstration_index=0,start_index=1+10*i))
    frozen=deepcopy(HumanPolicy(p.SEEDS[0],p.ARMS[0]).visual_encoder.backbone.state_dict())
    def factory(seed,arm):
        model=HumanPolicy(seed,arm);model.visual_encoder.backbone.load_state_dict(frozen);return model
    checkpoints=tmp_path/'checkpoints';checkpoints.mkdir();ledger=p.ComputeLedger(p.TRAIN_CAPS,seconds=600)
    with runner.environment_lock():
        rows=runner.fit_models({},items,factory=factory,device=torch.device('cpu'),ledger=ledger,event=lambda *_a,**_k:None,destination=checkpoints)
    assert ledger.counts['optimizer']['completed']==3000 and ledger.counts['frozen_encoder']['completed']==6000
    assert ledger.counts['frozen_encoder_image_rows']['completed']==480000 and ledger.counts['augmentation_integer_draws']['completed']==48000
    assert ledger.counts['identity_image_rows']['completed']==ledger.counts['shifted_image_rows']['completed']==240000
    for i in [0,2,4]:
        assert rows[i]['initial_state_sha256']==rows[i+1]['initial_state_sha256']
        assert rows[i]['sampling_sha256']==rows[i+1]['sampling_sha256']
        assert rows[i]['offsets_sha256'] is None and rows[i+1]['offsets_sha256'] is not None
    # Raw source preparation is mocked explicitly, not performed or inferred.
    for key,n in dict(dataset_items=3,source_sha=1,public_weight_sha=1,public_weight_load=1,hdf5_opens=2,hdf5_slices=15).items():ledger.counts[key]=dict(attempted=n,completed=n)
    training=dict(status='postgrasp_training_complete_pending_audit',models=rows,support=dict(items=3),window_ids=[[0,1+10*i] for i in range(3)],
        window_valid_lengths=[10]*3,demo_action_lengths={'0':31},ledger=ledger.snapshot())
    cfg=source_fixture(tmp_path);cfg['windows']={a:1 for a in p.ARMS}
    cfg['handoff_caps']=p.science.evaluation_caps(cfg,'handoff');cfg['full_caps']=p.science.evaluation_caps(cfg,'full')
    states=np.arange(19*92,dtype=np.float64).reshape(19,92);jobs=p.problems(cfg,'handoff');adapters=[]
    access=dict(numeric_rows_decoded=list(range(19)),global_to_local_index={str(i):i for i in range(19)},source_path=cfg['initial_bank']['path'],
        container_sha256='a'*64,pickle_header_sha256='b'*64,decoded_selected_bytes=19*92*8,skipped_rows_numerically_decoded=[],
        skipped_rows_buffered=False,used_pickle_or_torch_deserialization=False,selected_row_sha256={str(i):hashlib.sha256(states[i].tobytes()).hexdigest() for i in range(19)})
    def initial(ledger):
        ledger.begin('numeric_rows',19);ledger.begin('initial_row_loads');ledger.finish('numeric_rows',19);ledger.finish('initial_row_loads');return states,access
    def loader(seed,arm,ledger):
        ledger.call('checkpoint_sha',lambda:None);ledger.call('checkpoint_load',lambda:None)
        return ledger.call('model_create',lambda:dict(seed=seed,controller=arm))
    def adapter(_):
        value=Adapter(jobs[len(adapters)]);adapters.append(value);return value
    def predictor(model,observation,context,ledger):
        ledger.begin('temporal_rows')
        for _ in range(2):ledger.call('frozen_encoder',lambda x:None,np.zeros((1,3,128,128),np.uint8))
        for _ in range(2):ledger.call('spatial_readout',lambda x:None,np.zeros((1,512,4,4),np.float32))
        ledger.last_prediction_entropy=ledger.call('entropy_evaluation_summaries',lambda:entropy(1));ledger.finish('temporal_rows')
        return np.full(7,.1,np.float32),None
    def weights(model,seed,arm):return dict(seed=seed,controller=arm,weight_hash=next(r['checkpoint']['weight_hash'] for r in rows if r['seed']==seed and r['controller']==arm))
    evaluation=runner.evaluate_dataset(cfg,'handoff',model_loader=loader,initial_loader=initial,adapter_factory=adapter,predictor=predictor,
        weight_checker=weights,source_loader=runner.load_prefix,destination=Path(cfg['output'])/'handoff')
    assert not evaluation['decision']['passed'] and evaluation['ledger']['counts']['native_steps']['completed']==15980
    assert all(a.closed for a in adapters) and evaluation['ledger']['counts']['augmentation_rng_calls']['completed']==0
    context=mp.get_context('spawn');queue=context.Queue();child=context.Process(target=remote_audit,args=(queue,cfg,training,evaluation,frozen))
    child.start();receipt=queue.get(timeout=45);child.join(timeout=10)
    assert child.exitcode==0 and receipt['ok'],receipt
    assert receipt['training']['actual_optimizer_updates']==3000 and receipt['evaluation']['actual']['native_steps']==15980
    p.write_new(tmp_path/'human-completion.json',dict(status='invented_only_complete_train_and44_handoffs',receipt=receipt,research_payload_reads=0))
    p.write_new(Path(cfg['output'])/'handoff/completion.json',dict(status='complete_audited_postgrasp_handoff',decision=evaluation['decision']))
    calls=[]
    monkeypatch.setattr(driver,'prepare',lambda *args:(calls.append(args[-1]) or (cfg,tmp_path/'invented-binding.json')))
    monkeypatch.setattr(driver.p,'pin',lambda path:dict(path=str(path),sha256='0'*64));monkeypatch.setattr(driver,'launch',lambda *a,**kw:{})
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    import experiments.run_libero_source_internal_spt_spi_diagnostic_v2 as gpu
    monkeypatch.setattr(gpu,'idle_gpu',lambda *_:{})
    log=tmp_path/'driver';log.mkdir();driver.execute(tmp_path/'science',tmp_path/'binding',log,1)
    proof=json.loads((log/'evaluation-pipeline.json').read_text());assert proof['full_episodes']==0 and calls==['handoff','handoff']
    # Replay catches a swapped view, an altered individual offset, and labels.
    for field in ['view','offset','histogram','labels','batch']:
        bad=deepcopy(training);row=bad['models'][1]
        if field=='view':row['trace'][0]['offsets'].reverse()
        elif field=='offset':row['trace'][0]['offsets'][0][0][0]+=1
        elif field=='histogram':row['offset_axis_histograms'][0][0][0]+=1
        elif field=='labels':row['trace'][0]['nonvisual_hash_after']='0'*64
        else:
            first=row['trace'][0]['minibatch_ids'][0];row['trace'][0]['minibatch_ids'][0]=(first[0],first[1]+10)
        with pytest.raises(ValueError):audit.audit_training(dict(training_wall_seconds_max=600),bad,
            checkpoint_loader=lambda item:torch.load(item['path'],weights_only=True),initial_factory=factory)


@pytest.mark.parametrize('kind',['extra_encoder','extra_readout','wrong_readout'])
def test_forward_budget_stops_extra_work_before_execution(kind):
    ledger=p.ComputeLedger(p.TRAIN_CAPS);calls=dict(encoder=0,readout=0)
    class Target:
        sampling_arm=p.ARMS[1]
        def forward(self,images):
            for _ in range(3 if kind=='extra_encoder' else 2):
                ledger.call('frozen_encoder',lambda x:calls.__setitem__('encoder',calls['encoder']+1),images.reshape(80,3,128,128))
            for _ in range(3 if kind=='extra_readout' else 2):
                ledger.call('flat_readout' if kind=='wrong_readout' else 'spatial_readout',lambda x:calls.__setitem__('readout',calls['readout']+1),torch.zeros(80,512,4,4))
            return torch.zeros(8,10,7),None
    with pytest.raises((ValueError,RuntimeError)):ledger.call('train_forward',Target().forward,torch.zeros(8,10,3,128,128))
    assert calls['encoder']==2 and calls['readout']==(2 if kind=='extra_readout' else 0)


def test_evaluation_forbids_augmentation_and_training_locks_environment():
    cfg=json.loads(p.science.CONFIG.read_text());ledger=p.ComputeLedger(p.caps(cfg,'handoff'))
    with pytest.raises(ValueError,match='training-only'):ledger.transform(torch.zeros(8,10,3,128,128),torch.zeros(8,10,3,128,128),arm=p.ARMS[1])
    with runner.environment_lock():
        with pytest.raises(PermissionError):__import__('os').environ['KECRL_V7_INVALID_ENV_MUTATION']='1'


def test_existing_scientific_freeze_does_not_grant_payload_access():
    with pytest.raises((ValueError,KeyError)):p.preflight(p.science.CONFIG,p.science.FREEZE,'train')


def test_full_binding_denied_before_authorization_when_gate_rejects(tmp_path,monkeypatch):
    cfg=dict(output=str(tmp_path/'result'));base=Path(cfg['output']);(base/'train').mkdir(parents=True);(base/'handoff').mkdir()
    p.write_new(base/'train/completion.json',dict(status='complete_audited_postgrasp_training'))
    p.write_new(base/'handoff/completion.json',dict(status='complete_audited_postgrasp_handoff',decision=dict(passed=False)))
    monkeypatch.setattr(p,'preflight',lambda *_:(cfg,{}));monkeypatch.setattr(p,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='not admitted'):driver.prepare(tmp_path/'science',tmp_path/'binding','full')
    assert not (tmp_path/'configs').exists() and not (base/'full').exists()


def test_five_field_access_rejects_eef_query_attributes_action0_and_array_bypass(tmp_path):
    import h5py
    path=tmp_path/'invented.hdf5'
    with h5py.File(path,'w') as handle:
        for name in ['data/demo_0/obs/joint_states','data/demo_0/obs/ee_pos','data/demo_30/obs/joint_states','data/demo_0/actions']:handle.create_dataset(name,data=np.zeros((3,7)))
        handle.attrs['private']='sealed'
    ledger=p.ComputeLedger(p.TRAIN_CAPS)
    with runner.support_guard(str(path.resolve()),ledger),h5py.File(path,'r') as handle:
        assert handle['data/demo_0/obs/joint_states'][0:1].shape==(1,7)
        for name in ['data/demo_0/obs/ee_pos','data/demo_30/obs/joint_states']:
            with pytest.raises(PermissionError):handle[name]
        with pytest.raises(PermissionError):handle.attrs['private']
        with pytest.raises(ValueError):handle['data/demo_0/actions'][0:1]
        with pytest.raises(PermissionError):np.asarray(handle['data/demo_0/obs/joint_states'])
