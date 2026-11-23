"""One bounded source rebuild followed by three fixed zero-update probes."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import resource
import numpy as np
from experiments import libero_action_component_audit_execution as e


def bump(ledger,key,n):
    ledger.begin(key,n);ledger.finish(key,n)


def new_json(path,value):e.write_new(path,value)


def feature_arrays(c,items,encoder,ledger):
    """Same canonical batch80 preprocessing as the archived v3 encoder."""
    import torch
    from torch.utils.data import default_collate
    schema=c['input_packet']['members'];arrays={k:np.empty(v['shape'],dtype=v['dtype']) for k,v in schema.items()}
    for start in range(0,len(items),8):
        batch=default_collate(items[start:start+8]);n=len(items[start:start+8])
        for source,target in [('agentview_rgb','agent_features'),('eye_in_hand_rgb','hand_features')]:
            images=batch[source];b,t=images.shape[:2];bump(ledger,'padded_encoder_image_rows',b*t)
            with torch.no_grad():value=ledger.call('frozen_encoder_forwards',encoder,images.reshape(-1,3,128,128))
            arrays[target][start:start+n]=value.cpu().numpy().reshape(b,t,512,4,4)
        for source,target in [('joint_states','joint_states'),('gripper_states','gripper_states'),('actions','actions'),('valid_mask','valid_mask')]:
            arrays[target][start:start+n]=batch[source].cpu().numpy()
        arrays['demo_index'][start:start+n]=batch['demonstration_index'].numpy()
        arrays['start_index'][start:start+n]=batch['start_index'].numpy()
        arrays['demo_action_length'][start:start+n]=np.array([v['demo_action_length'] for v in items[start:start+n]])
    return arrays


def source_items(c,base,ledger,gate):
    import h5py
    from src.environments.libero_causal_t1_dataset import CausalT1LiberoSequenceDataset
    from experiments.run_libero_window_focus_v6 import support_guard
    metadata=json.loads(Path(c['parents']['window_metadata']['path']).read_text())
    split={k:json.loads(Path(v['path']).read_text()) for k,v in base['metadata'].items()}
    for item in base['metadata'].values():e.require(e.pin(item['path'])==item,'source metadata changed')
    items=[];slices=[];active=None
    with gate.operation(c['source']['path'],'load'),support_guard(c['source']['path'],ledger):
        old=h5py.Dataset.__getitem__
        def slicing(array,key,*args,**kwargs):
            e.require(active is not None,'source numeric slice outside admitted window')
            i,w=active;prefix=f"/data/demo_{w['demo']}/";member=array.name.removeprefix(prefix)
            e.require(array.name.startswith(prefix) and member in base['demonstration_fields'],'source member differs')
            lo=w['start']-(member!='actions');hi=lo+w['valid_length']
            e.require(isinstance(key,slice) and (key.start,key.stop,key.step)==(lo,hi,None)
                and not any(r['window']==i and r['member']==member for r in slices),'duplicate/noncausal source slice')
            value=old(array,key,*args,**kwargs);slices.append(dict(window=i,member=member,start=lo,stop=hi));return value
        h5py.Dataset.__getitem__=slicing
        try:
            dataset=CausalT1LiberoSequenceDataset(split['transfer'],split['dataset_manifest'],Path(c['data_root']),
                task_id=7,demonstration_role='meta_support',sequence_length=10,stride=10,access_phase='post_method_freeze',verify_sha256=False)
            try:
                e.require(len(dataset)==432,'source window count differs')
                for i,w in enumerate(metadata['windows']):
                    active=(i,w);row=ledger.call('dataset_items',dataset.__getitem__,i);active=None
                    e.require((int(row['demonstration_index']),int(row['start_index']),int(row['valid_mask'].sum()))==
                        (w['demo'],w['start'],w['valid_length']),'source window identity differs')
                    row['demo_action_length']=w['demo_action_length'];items.append(row)
                    bump(ledger,'valid_rgb_images',2*w['valid_length'])
                access=dataset.access_record
            finally:dataset.close()
        finally:h5py.Dataset.__getitem__=old
    e.require(len(slices)==2160,'source slice coverage differs')
    return items,metadata,access,slices


def preparation(c,b,binding):
    import torch
    from src.algorithms.libero_bc_policy import LiberoBCPolicyConfig
    from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
    from experiments.run_libero_pretrained_vision_control import tensor_hash
    runtime=e.runtime(c);base=json.loads(Path(c['parents']['base_science']['path']).read_text())
    destination=Path(c['input_packet']['path']).parent;e.require(not destination.exists(),'new input directory required');destination.mkdir(parents=True)
    ledger=e.AuditLedger(e.prep_caps(c));gate=e.PayloadGate()
    try:
        with gate.installed(),e.zero_update_guard():
            e.hash_admitted(gate,ledger,'source_sha',c['source'])
            e.hash_admitted(gate,ledger,'public_weight_sha',c['public_weights'])
            public=e.load_admitted(gate,ledger,'public_weight_load',c['public_weights'],lambda path:torch.load(path,map_location='cpu',weights_only=True))
            before=ledger.call('public_tensor_hash_checks',tensor_hash,public)
            historical=json.loads(Path(c['parents']['base_training']['path']).read_text())
            e.require(before==historical['public_state_sha256'],'public tensor state differs from v3')
            items,metadata,access,slices=source_items(c,base,ledger,gate)
            model=ledger.call('model_create',make_visual_readout_policy_v3,LiberoBCPolicyConfig(**c['policy']),
                arm='flat_zero_xyz',seed=c['seeds'][0],public_state=public).eval().requires_grad_(False)
            arrays=feature_arrays(c,items,model.visual_encoder.encode_frozen,ledger)
            e.check_packet(c,arrays,metadata)
            actual=ledger.call('feature_cache_hash_checks',e.legacy_feature_hash,arrays)
            e.require(actual==c['input_packet']['feature_hash_expected'],'historical feature cache hash mismatch; no continuation')
            e.require(ledger.call('public_tensor_hash_checks',tensor_hash,public)==before,'public tensor state mutated')
            hashes={k:ledger.call('packet_member_hashes',e.array_hash,v) for k,v in arrays.items()}
            path=Path(c['input_packet']['path'])
            with gate.operation(path,'write'):
                def save():
                    with path.open('xb') as handle:np.savez(handle,**arrays)
                ledger.call('packet_writes',save)
            with gate.operation(path,'hash'):packet=ledger.call('packet_file_hashes',e.pin,path)
            ledger.exact();e.require(not gate.denials,'payload access denial recorded')
            result=dict(status='source_packet_prepared_pending_independent_audit',formal_result=False,science=e.pin(e.science.CONFIG),
                binding=e.pin(binding),packet=packet,feature_hash=actual,member_hashes=hashes,public_tensor_hash=before,
                support_access=access,slices=slices,runtime=runtime,ledger=ledger.snapshot(),payload_events=gate.events,
                input_bytes=sum(v.nbytes for v in arrays.values()),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                optimizer_updates=0,native_steps=0,initial_state_reads=0)
            new_json(destination/'preparation.json',result)
        return dict(status=result['status'],feature_hash=actual,packet=packet)
    except BaseException as error:
        new_json(destination/'failure.json',dict(status='technical_preparation_failure',error=repr(error),ledger=ledger.snapshot(),no_automatic_retry=True));raise


@contextmanager
def instrument(model,ledger):
    import torch
    saved=[];pending=[]
    def replace(obj,name,fn):saved.append((obj,name,getattr(obj,name)));setattr(obj,name,fn)
    def forbidden(*args,**kwargs):raise PermissionError('image/backbone/entropy forward forbidden in source probe')
    feature=model.forward_feature_sequence
    def forward(agent,*args):
        rows=int(agent.shape[0]*agent.shape[1]);bump(ledger,'forward_rows',rows)
        value=ledger.call('policy_feature_forwards',feature,agent,*args);bump(ledger,'action_output_values',rows*7);return value
    replace(model,'forward_feature_sequence',forward)
    replace(model,'forward_sequence',forbidden);replace(model.visual_encoder,'encode_frozen',forbidden)
    replace(model.visual_encoder.backbone,'forward',forbidden);replace(model,'entropy_summary',forbidden)
    project=model.visual_encoder.projection;original=project.forward
    def project_forward(features):
        rows=int(features.shape[0]);bump(ledger,'spatial_image_rows',rows)
        for key,amount in [('spatial_heatmaps',rows*256),('spatial_probability_values',rows*256*16),
            ('spatial_coordinate_values',rows*256*2),('spatial_entropy_values',rows*256)]:bump(ledger,key,amount)
        return ledger.call('spatial_readouts',original,features)
    replace(project,'forward',project_forward)
    grad=torch.autograd.grad
    def query(scope,group,coordinates):
        e.require(not pending,'unfinished functional gradient query')
        ledger.begin('functional_gradient_queries');ledger.begin('gradient_returned_coordinates',coordinates);pending.append(coordinates)
    def gradient(*args,**kwargs):
        e.require(len(pending)==1,'functional query outside admitted component')
        result=grad(*args,**kwargs);n=pending.pop()
        e.require(sum(v.numel() for v in result)==n,'functional gradient coordinate count differs')
        ledger.finish('functional_gradient_queries');ledger.finish('gradient_returned_coordinates',n);return result
    replace(torch.autograd,'grad',gradient)
    try:yield query
    finally:
        for obj,name,value in reversed(saved):setattr(obj,name,value)


def model_probe(c,model,arrays,ledger):
    """One pass over every window, with functional component derivatives."""
    import torch
    from src.algorithms import libero_action_component_audit as a
    names=dict(model.named_parameters());blocks={name:[names[k] for k in shapes] for name,shapes in c['shared_blocks'].items()}
    e.require(all(list(names[k].shape)==shape for values in c['shared_blocks'].values() for k,shape in values.items()),'shared parameter shape mismatch')
    gradients={k:np.zeros((2,3,size),np.float64) for k,size in c['shared_coordinates'].items()}
    gram=np.zeros((2,2,len(c['graph']['batches']),3,3),np.float64);predictions=[];targets=[];late_rows=[];ids=[]
    losses=np.zeros((2,3),np.float64);counts={scope:c['scopes'][scope]['rows'] for scope in e.SCOPES}
    with instrument(model,ledger) as on_query:
        for j,batch in enumerate(c['graph']['batches']):
            lo=batch['window_start'];hi=lo+batch['windows'];sl=slice(lo,hi)
            tensor=lambda key:torch.from_numpy(arrays[key][sl].copy())
            masks=a.scope_masks(tensor('valid_mask'),tensor('start_index'),tensor('demo_action_length'))
            pred,_=model.forward_feature_sequence(tensor('agent_features'),tensor('hand_features'),tensor('joint_states'),tensor('gripper_states'))
            target=tensor('actions');pvalues=pred.detach().numpy();valid=masks['global'].numpy()
            values=a.component_gradients(pred,target,masks,counts,blocks,on_query=on_query)
            for si,scope in enumerate(e.SCOPES):
                for gi,group in enumerate(e.GROUPS):
                    value=values[scope,group];losses[si,gi]+=value['loss_contribution']
                    for block in e.BLOCKS:gradients[block][si,gi]+=value['vectors'][block].numpy()
                for bi,block in enumerate(e.BLOCKS):
                    vectors=np.stack([values[scope,group]['vectors'][block].numpy() for group in e.GROUPS])
                    gram[si,bi,j]=vectors@vectors.T
            predictions.append(pvalues[valid].copy());targets.append(target.numpy()[valid].copy())
            late_rows.append(masks['late_half'].numpy()[valid].copy())
            rows=np.stack(np.broadcast_arrays(arrays['demo_index'][sl,None],arrays['start_index'][sl,None]+np.arange(10),np.arange(lo,hi)[:,None]),axis=-1)
            ids.append(rows[valid].copy())
            bump(ledger,'valid_prediction_rows',int(valid.sum()));bump(ledger,'global_scope_rows',int(valid.sum()))
            bump(ledger,'late_scope_rows',int(masks['late_half'].sum()))
            ledger.check_time()
    e.require(all(v.grad is None for v in model.parameters()),'functional probe changed grad buffers')
    out=dict(prediction=np.concatenate(predictions),target=np.concatenate(targets),late_mask=np.concatenate(late_rows),row_ids=np.concatenate(ids),
        readout_gradient=gradients['readout'],fusion_gradient=gradients['fusion'],batch_gram=gram)
    report=describe(c,out);report['autograd_loss_contributions']=losses.tolist()
    return out,report


def describe(c,arrays):
    from src.algorithms import libero_action_component_audit as a
    out={}
    for si,scope in enumerate(e.SCOPES):
        mask=np.ones(len(arrays['prediction']),bool) if si==0 else arrays['late_mask'];stats=a.component_statistics(arrays['prediction'][mask],arrays['target'][mask])
        reports={};batch_geometry={}
        for bi,block in enumerate(e.BLOCKS):
            vectors={g:arrays[block+'_gradient'][si,gi] for gi,g in enumerate(e.GROUPS)}
            # Batch vectors are intentionally not archived; Gram is sufficient for geometry.
            batches=[geometry_from_gram(v,c['shared_coordinates'][block]) for v in arrays['batch_gram'][si,bi]]
            batch_geometry[block]=batches
            reports[block]=dict(aggregate=a.gradient_geometry(vectors),batches=batches,
                cancellation={g:a.cancellation_ratio(vectors[g],[r['norms'][g] for r in batches]) for g in e.GROUPS})
        out[scope]=dict(statistics=stats,blocks=reports,signal=a.seed_signal(stats['translation'],batch_geometry))
    return out


def geometry_from_gram(matrix,coordinates):
    """Use raw Gram entries directly, including exact zero diagonals."""
    eigen=np.linalg.eigvalsh(matrix)
    e.require(float(eigen.min())>=-1e-10*max(1.,float(np.trace(matrix))),'non-PSD gradient Gram')
    norms=np.sqrt(np.maximum(np.diag(matrix),0.));total=float(norms.sum());cosines={}
    for i,j in [(0,1),(0,2),(1,2)]:
        cosines[e.GROUPS[i]+'__'+e.GROUPS[j]]=None if min(norms[i],norms[j])<=1e-12 else float(np.clip(matrix[i,j]/(norms[i]*norms[j]),-1,1))
    return dict(coordinates=coordinates,gram=matrix.tolist(),norms=dict(zip(e.GROUPS,norms.tolist())),
        rms_gradients={g:float(norms[i]/np.sqrt(coordinates)) for i,g in enumerate(e.GROUPS)},
        norm_shares={g:None if total<=1e-12 else float(norms[i]/total) for i,g in enumerate(e.GROUPS)},
        cosines=cosines,norm_sum=total,combined_norm=float(np.sqrt(max(0.,float(matrix.sum())))),translation_dot_total=float(matrix[0].sum()))


def probe(c,b,binding):
    import torch
    from src.algorithms.libero_bc_policy import LiberoBCPolicyConfig
    from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
    from src.algorithms.libero_action_component_audit import audit_decision
    from experiments.run_libero_pretrained_vision_control import tensor_hash
    runtime=e.runtime(c);destination=Path(c['output'])/'probe';e.require(not destination.exists(),'new probe output required');destination.mkdir(parents=True)
    ledger=e.AuditLedger(c['primary_caps']);gate=e.PayloadGate();models=[];bytes_total=file_total=0
    try:
        with gate.installed(),e.zero_update_guard(allow_functional=True):
            e.hash_admitted(gate,ledger,'input_packet_hashes',b['packet'])
            arrays=e.load_admitted(gate,ledger,'input_packet_loads',b['packet'],lambda path:e.read_npz(path,c['input_packet']['members'],bytes_max=c['input_packet']['uncompressed_bytes']))
            metadata=json.loads(Path(c['parents']['window_metadata']['path']).read_text());e.check_packet(c,arrays,metadata)
            for row in c['checkpoints']:
                item=row['checkpoint'];seed=row['seed']
                e.hash_admitted(gate,ledger,'checkpoint_hashes',item)
                checkpoint=e.load_admitted(gate,ledger,'checkpoint_loads',item,lambda path:torch.load(path,map_location='cpu',weights_only=True))
                e.require(checkpoint['seed']==seed and checkpoint['controller']==row['controller'] and checkpoint['updates']==500,'last500 checkpoint identity differs')
                model=ledger.call('model_creates',make_visual_readout_policy_v3,LiberoBCPolicyConfig(**c['policy']),arm=row['controller'],seed=seed)
                model.load_state_dict(checkpoint['state_dict'],strict=True);model.eval()
                e.require(sum(v.numel() for v in model.parameters() if v.requires_grad)==c['trainable_parameters'],'active parameter mask differs')
                before=ledger.call('state_tensor_hash_checks',tensor_hash,model.state_dict())
                e.require(before==item['weight_hash'],'saved tensor hash differs')
                values,report=model_probe(c,model,arrays,ledger)
                after=ledger.call('state_tensor_hash_checks',tensor_hash,model.state_dict());e.require(after==before,'probe updated model tensors')
                bump(ledger,'saved_aggregate_gradient_coordinates',sum(values[k+'_gradient'].size for k in e.BLOCKS))
                path=destination/f'seed{seed}-diagnostics.npz'
                bytes_total+=sum(v.nbytes for v in values.values());e.require(bytes_total<=c['primary_caps']['diagnostic_uncompressed_bytes_max'],'diagnostic byte cap')
                def save():
                    with gate.operation(path,'write'),path.open('xb') as handle:np.savez(handle,**values)
                    with gate.operation(path,'hash'):return e.pin(path)
                archive=ledger.call('diagnostic_archives',save);file_total+=path.stat().st_size
                e.require(file_total<=c['primary_caps']['diagnostic_file_bytes_max'],'diagnostic file cap')
                models.append(dict(seed=seed,controller=row['controller'],checkpoint=item,weight_before=before,weight_after=after,
                    diagnostic=archive,diagnostic_bytes=sum(v.nbytes for v in values.values()),scopes=report))
                del model,checkpoint,values
            decision=audit_decision({str(r['seed']):r['scopes']['late_half']['signal'] for r in models})
            supplemental=e.requested_signal({str(r['seed']):{k:dict(translation=r['scopes'][k]['statistics']['translation'],signal=r['scopes'][k]['signal']) for k in e.SCOPES} for r in models})
            ledger.exact();e.require(not gate.denials,'payload gate denial')
            result=dict(status='component_probe_complete_pending_independent_audit',formal_result=False,science=e.pin(e.science.CONFIG),
                binding=e.pin(binding),packet=b['packet'],runtime=runtime,models=models,decision=decision,supplemental_requested_signal=supplemental,
                ledger=ledger.snapshot(),payload_events=gate.events,diagnostic_bytes=bytes_total,diagnostic_file_bytes=file_total,
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,optimizer_updates=0,native_steps=0,initial_state_reads=0)
            e.require(len(json.dumps(result).encode())<=c['primary_caps']['JSON_output_bytes_max'],'JSON output cap')
            new_json(destination/'result.json',result)
        return dict(status=result['status'],decision=decision,supplemental_requested_signal=supplemental)
    except BaseException as error:
        new_json(destination/'failure.json',dict(status='technical_component_probe_failure',error=repr(error),ledger=ledger.snapshot(),completed_seeds=[r['seed'] for r in models],no_automatic_retry=True));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['preparation','probe'],required=True);parser.add_argument('--binding',type=Path,required=True)
    args=parser.parse_args();cfg,bound=e.preflight(args.binding,args.stage)
    print(json.dumps(preparation(cfg,bound,args.binding) if args.stage=='preparation' else probe(cfg,bound,args.binding),allow_nan=False))
