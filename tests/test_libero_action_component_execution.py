"""Invented full432-row workflow and access refusal; no research payloads."""
from copy import deepcopy
import json
import math
import multiprocessing as mp
from pathlib import Path
import numpy as np
import pytest
import torch
from torch import nn
from experiments import libero_action_component_audit_execution as e
from experiments import run_libero_action_component_audit as runner
from experiments import audit_libero_action_component_audit as independent
from src.algorithms import libero_action_component_audit as formula

torch.set_num_threads(1)


def cfg():return json.loads(e.science.CONFIG.read_text())


class TinyProjection(nn.Module):
    def __init__(self):super().__init__();self.weight=nn.Parameter(torch.tensor([[.2,.3],[-.1,.5]]))
    def forward(self,x):return x@self.weight.T


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__();self.visual_encoder=nn.Module();self.visual_encoder.projection=TinyProjection();self.visual_encoder.backbone=nn.Identity()
        self.fusion=nn.Linear(4,7)
    def forward_feature_sequence(self,a,b,j,g):
        n,t=a.shape[:2];x=self.visual_encoder.projection(a.reshape(-1,2));y=self.visual_encoder.projection(b.reshape(-1,2))
        return torch.tanh(self.fusion(torch.cat([x,y],-1).reshape(n,t,4))),None
    def forward_sequence(self,*args):raise AssertionError('pixels forbidden')
    def entropy_summary(self,*args):raise AssertionError('entropy summary forbidden')


def human():
    c=cfg();meta=json.loads(Path(c['parents']['window_metadata']['path']).read_text());rng=np.random.default_rng(443)
    arrays={k:rng.normal(size=(432,10,2)).astype(np.float32) for k in ['agent_features','hand_features']}
    arrays.update(joint_states=np.zeros((432,10,7),np.float32),gripper_states=np.zeros((432,10,2),np.float32),actions=rng.uniform(-1,1,(432,10,7)).astype(np.float32),
        valid_mask=np.arange(10)[None,:]<np.array([w['valid_length'] for w in meta['windows']])[:,None],
        demo_index=np.array([w['demo'] for w in meta['windows']],np.int64),start_index=np.array([w['start'] for w in meta['windows']],np.int64),
        demo_action_length=np.array([w['demo_action_length'] for w in meta['windows']],np.int64))
    arrays['actions'][~arrays['valid_mask']]=0
    model=TinyPolicy();model.visual_encoder.encode_frozen=lambda *_:pytest.fail('no backbone')
    named=dict(model.named_parameters());c['shared_blocks']={b:{k:list(v.shape) for k,v in named.items() if k.startswith(prefix)} for b,prefix in [('readout','visual_encoder.projection.'),('fusion','fusion.')]}
    c['shared_coordinates']={b:sum(math.prod(v) for v in values.values()) for b,values in c['shared_blocks'].items()}
    cap=deepcopy(c['primary_caps']);cap['gradient_returned_coordinates']=972*sum(c['shared_coordinates'].values())
    return c,meta,arrays,model,cap


def isolated_check(queue,c,arrays,record,meta):
    try:
        checks=independent.Checks();value=independent.check_model(c,arrays,record,checks,meta)
        queue.put(dict(ok=True,checks=checks.count,signals={k:v['signal'] for k,v in value.items()}))
    except BaseException as error:queue.put(dict(ok=False,error=repr(error)))


def test_full432_window_three_seed_probe_envelope_and_separate_numpy_process(tmp_path):
    torch.manual_seed(774);c,meta,arrays,model,caps=human();ledger=e.AuditLedger(caps);reports=[];hash_before={k:v.clone() for k,v in model.state_dict().items()}
    for seed in c['seeds']:
        with e.zero_update_guard(allow_functional=True):values,report=runner.model_probe(c,model,arrays,ledger)
        e.require(values['prediction'].shape==(4188,7) and int(values['late_mask'].sum())==2103,'invented exact scope')
        reports.append(report)
        context=mp.get_context('spawn');queue=context.Queue();process=context.Process(target=isolated_check,args=(queue,c,values,dict(scopes=report),meta))
        process.start();out=queue.get(timeout=30);process.join(timeout=10)
        assert process.exitcode==0 and out['ok'],out
        assert out['signals']=={k:report[k]['signal'] for k in e.SCOPES}
        with (tmp_path/f'human-{seed}.npz').open('xb') as handle:np.savez(handle,**values)
    for key in ['policy_feature_forwards','functional_gradient_queries','gradient_returned_coordinates','forward_rows','spatial_readouts','spatial_image_rows','spatial_heatmaps','spatial_probability_values','spatial_coordinate_values','spatial_entropy_values','action_output_values','valid_prediction_rows','global_scope_rows','late_scope_rows']:
        assert ledger.counts[key]==dict(attempted=caps[key],completed=caps[key])
    assert all(torch.equal(v,hash_before[k]) and v.grad is None for k,v in model.named_parameters())
    for key in ['optimizer_steps','optimizer_creates','parameter_updates','gradient_clips','hdf5_opens','rgb_decodes','frozen_encoder_forwards','native_steps','initial_state_reads']:
        assert ledger.counts[key]==dict(attempted=0,completed=0)


def test_legacy_numpy_cache_hash_matches_archived_torch_algorithm():
    from experiments.run_libero_restricted_vision_finetune import cache_hash
    a=np.arange(48,dtype=np.float32).reshape(3,2,2,4);h=a[:,::-1].copy()
    arrays=dict(agent_features=a,hand_features=h)
    rows=[dict(agent=torch.from_numpy(a[i]),hand=torch.from_numpy(h[i])) for i in range(3)]
    expected=cache_hash(rows);assert e.legacy_feature_hash(arrays)==expected
    arrays['hand_features'][0,0,0,0]+=1
    assert e.legacy_feature_hash(arrays)!=expected


@pytest.mark.parametrize('operation',['read','write','osopen','npz'])
def test_payload_gate_denies_unadmitted_file_access(tmp_path,operation):
    path=tmp_path/'source.pt';path.write_bytes(b'example');gate=e.PayloadGate()
    with gate.installed():
        with pytest.raises(PermissionError):
            if operation=='read':path.read_bytes()
            elif operation=='write':path.write_bytes(b'bad')
            elif operation=='osopen':__import__('os').open(path,__import__('os').O_RDONLY)
            else:np.savez(tmp_path/'foreign.npz',x=np.ones(2))
    assert len(gate.denials)>=1 and path.read_bytes()==b'example'


def test_payload_gate_admits_one_explicit_operation_and_refuses_nested_or_write(tmp_path):
    path=tmp_path/'source.pt';path.write_bytes(b'example');gate=e.PayloadGate()
    with gate.installed(),gate.operation(path,'load'):
        assert path.read_bytes()==b'example'
        with pytest.raises(PermissionError):path.write_bytes(b'bad')
        with pytest.raises(ValueError):
            with gate.operation(path,'hash'):pass
    assert path.read_bytes()==b'example'


@pytest.mark.parametrize('operation',['optimizer','tensor_backward','autograd_backward','gradient','clip','zero_grad'])
def test_zero_update_guard_rejects_all_unapproved_mutation_routes(operation):
    x=nn.Parameter(torch.ones(2));model=nn.Linear(2,1)
    with e.zero_update_guard(),pytest.raises(PermissionError):
        if operation=='optimizer':torch.optim.Adam([x])
        elif operation=='tensor_backward':x.sum().backward()
        elif operation=='autograd_backward':torch.autograd.backward(x.sum())
        elif operation=='gradient':torch.autograd.grad(x.sum(),[x])
        elif operation=='clip':torch.nn.utils.clip_grad_norm_([x],1.)
        else:model.zero_grad()


@pytest.mark.parametrize('mutation',['member','shape','nan','object'])
def test_npz_schema_rejects_bad_new_archive(tmp_path,mutation):
    path=tmp_path/'invented.npz';schema=dict(x=dict(shape=[2],dtype='float32'));arrays=dict(x=np.ones(2,np.float32))
    if mutation=='member':arrays['foreign']=np.ones(2)
    elif mutation=='shape':arrays['x']=np.ones(3,np.float32)
    elif mutation=='nan':arrays['x'][0]=np.nan
    else:arrays['x']=np.array(['x','y'],dtype=object)
    np.savez(path,**arrays)
    with pytest.raises(ValueError):e.read_npz(path,schema,bytes_max=64)


@pytest.mark.parametrize('mutation',['ids','mask','padding','range'])
def test_packet_causality_and_scope_fail_closed(mutation):
    c,meta,arrays,model,caps=human();e.check_packet(c,arrays,meta)
    if mutation=='ids':arrays['start_index'][0]=0
    elif mutation=='mask':arrays['valid_mask'][0,0]=False
    elif mutation=='padding':arrays['actions'][~arrays['valid_mask']]=1
    else:arrays['actions'][0,0,0]=2
    with pytest.raises(ValueError):e.check_packet(c,arrays,meta)


def test_instrument_rejects_unadmitted_functional_query_and_extra_forward():
    c,meta,arrays,model,caps=human();ledger=e.AuditLedger(caps)
    with runner.instrument(model,ledger):
        with pytest.raises(ValueError):torch.autograd.grad(model.fusion.weight.sum(),[model.fusion.weight])
        with pytest.raises(PermissionError):model.forward_sequence(None)
        with pytest.raises(PermissionError):model.visual_encoder.encode_frozen(None)
        with pytest.raises(PermissionError):model.entropy_summary()
    ledger=e.AuditLedger({'operation':1});assert ledger.call('operation',lambda:3)==3
    with pytest.raises(RuntimeError):ledger.call('operation',lambda:pytest.fail('cap must reject before work'))


def test_independent_formula_and_frozen_decision_agree_on_synthetic_boundaries():
    checks=independent.Checks();independent.analytic_self_check(checks)
    for scale in [0.,.3,.5,1.,-1.]:
        t=np.full((200,7),.04);p=t*scale
        checks.same(independent.statistics(p,t),formula.component_statistics(p,t),'independent statistics')
    assert checks.count>100
    for vectors in [dict(translation=[1.,0.],rotation=[-2.,0.],gripper=[0.,3.]),{g:[0.,0.] for g in e.GROUPS}]:
        matrix=np.stack(list(vectors.values()));checks.same(independent.geometry(matrix@matrix.T,2),formula.gradient_geometry(vectors),'gradient geometry')


def test_primary_and_requested_signals_remain_distinct_and_no_training_authority():
    t=np.tile([.04,0.,0.,0.,0.,0.,0.],(200,1));stats=independent.statistics(t*.3,t)
    zero=independent.geometry(np.eye(3),2);batches={k:[deepcopy(zero) for _ in range(8)] for k in e.BLOCKS}
    s=independent.signal(stats['translation'],batches)
    assert s['shrinkage_signal'] and not s['joint_weighting_signal']
    scopes={str(seed):{scope:dict(statistics=stats,signal=s) for scope in e.SCOPES} for seed in [20261106,20261107,20261108]}
    primary=independent.decision({k:v['late_half']['signal'] for k,v in scopes.items()});broad=independent.requested(scopes)
    assert primary['status']=='mixed_or_insufficient_evidence' and broad['triggered']
    assert not broad['v7_training_authorized'] and not primary['global_causal_exclusion']


def test_full_invented_source_hdf5_causal_rebuild_and_108_encoder_calls(tmp_path):
    import h5py
    c=cfg();base=json.loads(Path(c['parents']['base_science']['path']).read_text());metadata=json.loads(Path(c['parents']['window_metadata']['path']).read_text())
    source=tmp_path/'invented-source.hdf5'
    with h5py.File(source,'w') as file:
        data=file.create_group('data')
        for demo,length in metadata['demo_action_lengths'].items():
            d=data.create_group('demo_'+demo);obs=d.create_group('obs')
            for name,shape,value in [('agentview_rgb',(length,128,128,3),127),('eye_in_hand_rgb',(length,128,128,3),31),
                ('joint_states',(length,7),.1),('gripper_states',(length,2),.2)]:
                obs.create_dataset(name,shape=shape,dtype='uint8' if name.endswith('rgb') else 'float32',fillvalue=value)
            d.create_dataset('actions',shape=(length,7),dtype='float32',fillvalue=.03)
    manifest=json.loads(Path(base['metadata']['dataset_manifest']['path']).read_text())
    row=next(r for r in manifest['files'] if r['task_id']==7);row.update(path=source.name,size_bytes=source.stat().st_size,sha256='0'*64)
    manifest_path=tmp_path/'invented-manifest.json';e.write_new(manifest_path,manifest)
    base['metadata']['dataset_manifest']=e.pin(manifest_path);c['data_root']=str(tmp_path);c['source']=dict(path=str(source),sha256='0'*64)
    ledger=e.AuditLedger(e.prep_caps(c));gate=e.PayloadGate()
    with gate.installed():items,meta,access,slices=runner.source_items(c,base,ledger,gate)
    assert not gate.denials and len(slices)==2160 and access['t0_excluded'] and list(access['demonstration_indices'])==list(range(30))
    def encoder(images):return images[:,0,0,0].float()[:,None,None,None].expand(-1,512,4,4)
    arrays=runner.feature_arrays(c,items,encoder,ledger);e.check_packet(c,arrays,meta);del items
    for key,count in [('hdf5_opens',2),('hdf5_slices',2160),('dataset_items',432),('valid_rgb_images',8376),('padded_encoder_image_rows',8640),('frozen_encoder_forwards',108)]:
        assert ledger.counts[key]==dict(attempted=count,completed=count)
    path=tmp_path/'invented-source-packet.npz'
    with path.open('xb') as handle:np.savez(handle,**arrays)
    again=e.read_npz(path,c['input_packet']['members'],bytes_max=c['input_packet']['uncompressed_bytes'])
    assert e.legacy_feature_hash(again)==e.legacy_feature_hash(arrays)
    assert sum(v.nbytes for v in again.values())==283406688


def test_driver_stops_after_first_worker_failure_without_launching_auditor(tmp_path,monkeypatch):
    from experiments import execute_libero_action_component_audit as driver
    c=cfg();c['output']=str(tmp_path/'new-results');root=tmp_path/'root'
    (root/'logs/libero-task7-action-component-execution-20261119-v1').mkdir(parents=True)
    monkeypatch.setattr(e,'ROOT',root);monkeypatch.setattr(e,'preflight',lambda *a:(c,{}));calls=[]
    def fail(*args):calls.append(args);raise RuntimeError('invented primary failure')
    monkeypatch.setattr(driver,'child',fail)
    with pytest.raises(RuntimeError,match='invented primary failure'):driver.execute(tmp_path/'binding.json','preparation')
    assert len(calls)==1 and calls[0][0]=='run_libero_action_component_audit'
    failure=root/'logs/libero-task7-action-component-execution-20261119-v1/preparation-driver-failure.json'
    assert json.loads(failure.read_text())['status']=='stopped_without_automatic_retry'
    assert not Path(c['output']).exists()
