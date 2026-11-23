"""Online paired500 pixel training and unchanged strict-prefix evaluation."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import resource
import subprocess
import sys
import numpy as np
from experiments import libero_random_shift_execution_v7 as p
from experiments.libero_random_shift_execution_v7 import ComputeLedger
from experiments.run_libero_pretrained_vision_control import tensor_hash,runtime
from experiments.run_libero_eef_xyz_control import cpu_copy,check_runtime
from experiments.run_libero_window_focus_v6 import support_guard


def masked_hash(model,names):return tensor_hash({k:v for k,v in model.state_dict().items() if k not in names})
def shared_hash(model):return tensor_hash({k:v for k,v in model.state_dict().items() if not k.startswith('visual_encoder.projection.')})


@contextmanager
def environment_lock():
    before=dict(os.environ);put,unset=os.putenv,os.unsetenv
    def deny(*args,**kwargs):raise PermissionError('training process environment is frozen at launch')
    os.putenv,os.unsetenv=deny,deny
    try:yield
    finally:
        os.putenv,os.unsetenv=put,unset
        p.require(dict(os.environ)==before,'training process environment mutated')


def fit_one(model,items,*,seed,arm,device,ledger,event):
    import torch
    from torch.utils.data import default_collate
    from src.algorithms.libero_bc_policy import masked_behavior_cloning_loss
    model.train();parameters=[v for v in model.parameters() if v.requires_grad]
    optimizer=torch.optim.Adam(parameters,lr=.0003,betas=(.9,.999),eps=1e-8,weight_decay=0.)
    batches=torch.Generator().manual_seed(seed+7*10000+777)
    augment=torch.Generator().manual_seed(seed+9700001) if arm==p.ARMS[1] else None
    sampling=hashlib.sha256();offset_digest=hashlib.sha256();trace=[];offset_counts=np.zeros((2,2,9),np.int64)
    for update in range(500):
        ledger.begin('minibatch_window_draws',8)
        indices=ledger.call('minibatch_rng_calls',lambda:torch.randint(len(items),(8,),generator=batches).tolist())
        ledger.finish('minibatch_window_draws',8)
        raw=default_collate([items[i] for i in indices]);ids=[(int(items[i]['demonstration_index']),int(items[i]['start_index'])) for i in indices]
        sampling.update(json.dumps(ids).encode())
        batch={k:v.to(device) if torch.is_tensor(v) else v for k,v in raw.items()}
        before=tensor_hash({k:batch[k] for k in ['joint_states','gripper_states','actions','valid_mask']})
        images,offsets=ledger.transform(batch['agentview_rgb'],batch['eye_in_hand_rgb'],arm=arm,generator=augment)
        coords=None if offsets is None else offsets.tolist()
        if coords is not None:
            ledger.begin('offset_trace_hash_updates');offset_digest.update(json.dumps(coords).encode());ledger.finish('offset_trace_hash_updates')
            for view in range(2):
                for axis in range(2):
                    for value in offsets[view,:,axis].tolist():offset_counts[view,axis,value+4]+=1
        optimizer.zero_grad(set_to_none=True)
        prediction,_=ledger.call('train_forward',model.forward_sequence,*images,batch['joint_states'],batch['gripper_states'])
        entropy=ledger.call('entropy_training_summaries',model.entropy_summary,batch['valid_mask'])
        after=tensor_hash({k:batch[k] for k in ['joint_states','gripper_states','actions','valid_mask']})
        p.require(before==after,'augmentation/forward changed labels or proprioception')
        loss=masked_behavior_cloning_loss(prediction,batch['actions'],batch['valid_mask']);p.require(torch.isfinite(loss).item(),'nonfinite training loss')
        ledger.call('backward',loss.backward)
        norm=torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
        xyz=float(model.fusion[0].weight.grad[:,-3:].norm());conv=float(model.visual_encoder.projection.channel_projection.weight.grad.norm())
        ledger.call('optimizer',optimizer.step)
        row=dict(update=update+1,loss=float(loss.detach()),gradient_norm=float(norm),valid_rows=int(batch['valid_mask'].sum()),
            minibatch_ids=ids,spatial_entropy=entropy,xyz_gradient_norm=xyz,conv_gradient_norm=conv,
            offsets=coords,nonvisual_hash_before=before,nonvisual_hash_after=after)
        trace.append(row);event('optimizer_update',seed=seed,controller=arm,**row)
    steps=[int(v['step'].item()) for v in optimizer.state.values()]
    p.require(len(steps)==len(parameters) and set(steps)=={500},'actual Adam steps not500')
    model.eval().requires_grad_(False);model.zero_grad(set_to_none=True)
    return dict(trace=trace,sampling_sha256=sampling.hexdigest(),offsets_sha256=offset_digest.hexdigest() if augment is not None else None,
        offset_axis_histograms=offset_counts.tolist() if augment is not None else None,optimizer_defaults=optimizer.defaults,
        actual_optimizer_steps=steps,trainable_parameters=sum(v.numel() for v in parameters))


def fit_models(cfg,items,*,factory,device,ledger,event,destination,gate=None):
    import torch
    rows=[]
    for seed in p.SEEDS:
        paired=[]
        for arm in p.ARMS:
            model=ledger.call('model_create',factory,seed,arm);model.compute_guard=ledger.call
            names=[k for k,v in model.named_parameters() if v.requires_grad];initial=tensor_hash(model.state_dict());shared=shared_hash(model)
            shapes={k:list(v.shape) for k,v in model.named_parameters() if k in names};frozen=masked_hash(model,names)
            fitted=fit_one(model,items,seed=seed,arm=arm,device=device,ledger=ledger,event=event)
            p.require(masked_hash(model,names)==frozen,'frozen backbone/BN/buffers changed')
            optimizer=cpu_copy(ledger.optimizer_ref.state_dict());state=cpu_copy(model.state_dict());path=Path(destination)/f'task7-seed{seed}-{arm}-u500.pt'
            ledger.begin('checkpoint')
            payload=dict(state_dict=state,optimizer_state=optimizer,seed=seed,controller=arm,updates=500)
            if gate is None:
                with path.open('xb') as handle:torch.save(payload,handle)
                checkpoint=p.pin(path)
            else:
                with gate.operation(path,'write'),path.open('xb') as handle:torch.save(payload,handle)
                with gate.operation(path,'hash'):checkpoint=p.pin(path)
            ledger.finish('checkpoint');checkpoint['weight_hash']=tensor_hash(state)
            row=dict(seed=seed,controller=arm,checkpoint=checkpoint,initial_state_sha256=initial,initial_shared_sha256=shared,
                immutable_sha256=frozen,trainable_names=names,parameter_shapes=shapes,total_parameters=sum(v.numel() for v in model.parameters()),**fitted)
            rows.append(row);paired.append(row);event('model_complete',seed=seed,controller=arm)
            ledger.optimizer_ref=None;del model,state,optimizer,payload
        p.require(paired[0]['initial_state_sha256']==paired[1]['initial_state_sha256'] and paired[0]['sampling_sha256']==paired[1]['sampling_sha256'],
            'paired full initialization or500 minibatches differ')
    return rows


def training_runtime(cfg):
    import torch
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    p.require(cfg['training_device']=='cuda:0' and os.environ.get('CUDA_VISIBLE_DEVICES')=='0','frozen GPU0 training required')
    gpu=idle_gpu(0);p.require(gpu['target_gpu'][1]==cfg['runtime_selection']['GPU_UUID'],'GPU0 UUID differs from calibration')
    p.require(torch.cuda.is_available() and torch.cuda.device_count()==1,'one pinned CUDA device required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_float32_matmul_precision('highest')
    torch.cuda.reset_peak_memory_stats()
    return torch.device('cuda:0'),dict(device='cuda:0',physical_GPU=0,UUID=cfg['runtime_selection']['GPU_UUID'],float32=True,AMP=False,TF32=False,
        deterministic_algorithms=True,cudnn_deterministic=True,cudnn_benchmark=False,cpu_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),gpu_before=gpu)


def source_items(cfg,ledger,gate):
    import h5py
    from src.environments.libero_causal_t1_dataset import CausalT1LiberoSequenceDataset
    metadata={k:json.loads(Path(v['path']).read_text()) for k,v in cfg['metadata'].items()}
    for item in cfg['metadata'].values():p.require(p.pin(item['path'])==item,'support metadata changed')
    windows=json.loads(Path(cfg['parents']['window_metadata']['path']).read_text());active=None;slices=[];items=[]
    with gate.operation(cfg['source']['path'],'load'),support_guard(cfg['source']['path'],ledger):
        old=h5py.Dataset.__getitem__
        def read(array,key,*args,**kwargs):
            p.require(active is not None,'numeric source slice outside admitted window');i,w=active
            prefix=f"/data/demo_{w['demo']}/";field=array.name.removeprefix(prefix);lo=w['start']-(field!='actions');hi=lo+w['valid_length']
            p.require(array.name.startswith(prefix) and field in p.HDF5_FIELDS and isinstance(key,slice)
                and (key.start,key.stop,key.step)==(lo,hi,None) and not any(r['window']==i and r['field']==field for r in slices),'source causal slice differs')
            value=old(array,key,*args,**kwargs);slices.append(dict(window=i,field=field,start=lo,stop=hi));return value
        h5py.Dataset.__getitem__=read
        try:
            dataset=CausalT1LiberoSequenceDataset(metadata['transfer'],metadata['dataset_manifest'],Path(cfg['data_root']),
                task_id=7,demonstration_role='meta_support',sequence_length=10,stride=10,access_phase='post_method_freeze',verify_sha256=False)
            try:
                p.require(len(dataset)==432,'source432 windows required')
                for i,w in enumerate(windows['windows']):
                    active=(i,w);row=ledger.call('dataset_items',dataset.__getitem__,i);active=None
                    p.require((int(row['demonstration_index']),int(row['start_index']),int(row['valid_mask'].sum()))==(w['demo'],w['start'],w['valid_length']),'source window identity differs')
                    items.append(row)
                access=dataset.access_record
            finally:dataset.close()
        finally:h5py.Dataset.__getitem__=old
    p.require(len(slices)==2160,'source2160 slices required');return items,access,windows,slices


def train(config,binding):
    import torch
    from experiments.libero_action_component_audit_execution import PayloadGate,hash_admitted,load_admitted
    cfg,_=p.preflight(config,binding,'train');check_runtime(cfg,'train');device,runtime_record=training_runtime(cfg)
    # Load libraries before freezing environment mutation routes.
    import h5py,torchvision
    base=Path(cfg['output'])/'train';p.require(not base.exists(),'new v7 training output required');base.mkdir(parents=True)
    destination=Path(cfg['checkpoint_directory']);p.require(not destination.exists(),'new last500 checkpoint directory required');destination.mkdir(parents=True)
    ledger=ComputeLedger(p.TRAIN_CAPS,seconds=600);gate=PayloadGate();rows=[]
    with (base/'events.jsonl').open('x') as events:
        def event(kind,**values):events.write(json.dumps(dict(event=kind,**values),allow_nan=False)+'\n');events.flush()
        try:
            with gate.installed(),environment_lock():
                hash_admitted(gate,ledger,'public_weight_sha',cfg['public_weights'])
                public=load_admitted(gate,ledger,'public_weight_load',cfg['public_weights'],lambda path:torch.load(path,map_location='cpu',weights_only=True))
                before=tensor_hash(public);hash_admitted(gate,ledger,'source_sha',cfg['source'])
                items,access,windows,slices=source_items(cfg,ledger,gate)
                def factory(seed,arm):
                    model=p.make_policy(cfg['policy'],arm=arm,seed=seed,public_state=public).to(device)
                    p.require(sum(v.numel() for v in model.parameters() if v.requires_grad)==1499144,'production parameter budget differs');return model
                rows=fit_models(cfg,items,factory=factory,device=device,ledger=ledger,event=event,destination=destination,gate=gate)
                p.require(tensor_hash(public)==before and not gate.denials,'public input mutation or payload denial')
                for k,v in ledger.counts.items():p.require(v==dict(attempted=p.TRAIN_CAPS[k],completed=p.TRAIN_CAPS[k]),'exact train envelope differs: '+k)
                ledger.check_time()
                result=dict(status='postgrasp_training_complete_pending_audit',formal_result=False,science=p.pin(config),binding=p.pin(binding),models=rows,
                    support_access=access,demo_action_lengths=windows['demo_action_lengths'],support=dict(items=len(items),raw_bytes=sum(v.numel()*v.element_size() for row in items for v in row.values() if torch.is_tensor(v)),online_encoding=True),
                    window_ids=[(int(v['demonstration_index']),int(v['start_index'])) for v in items],window_valid_lengths=[int(v['valid_mask'].sum()) for v in items],
                    source_slices=slices,public_state_sha256=before,ledger=ledger.snapshot(),runtime_device=runtime_record,payload_events=gate.events,
                    cuda_peak_bytes=torch.cuda.max_memory_allocated(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                p.write_new(base/'training.json',result)
            return dict(status=result['status'],models=6,optimizer_updates=3000,seconds=result['ledger']['elapsed_seconds'])
        except BaseException as error:
            p.write_new(base/'failure.json',dict(status='technical_v7_training_failure',error=repr(error),completed=rows,ledger=ledger.snapshot(),no_automatic_retry=True));raise


def load_prefix(source):
    original,size=p.previous.analysis.read_episode(source['source'],source,source['condition']);a=source['anchor_step']
    p.require(original['stabilization_steps']==5 and original['steps']>a,'source prefix/terminal differs')
    trace=original['trace'][:a+1];run=0
    for row in trace:
        for field,n in [('joint_state',7),('gripper_state',2)]:
            value=np.asarray(row[field],np.float64);p.require(value.shape==(n,) and np.isfinite(value).all(),'invalid prefix state')
        if row['step']==0:continue
        raw=np.asarray(row['raw_action'],np.float64);applied=np.asarray(row['applied_action'],np.float64)
        p.require(raw.shape==applied.shape==(7,) and np.isfinite(raw).all() and np.isfinite(applied).all()
            and np.abs(raw).max()<=1 and np.abs(applied).max()<=1,'invalid prefix action')
        run=min(6,run+1) if raw[6]>0 else 0;masked=source['condition']=='confirm5' and 0<run<=5
        expected=raw.copy()
        if masked:expected[6]=0
        p.require(type(row['positive_run']) is int and type(row['masked']) is bool and row['positive_run']==run
            and row['masked']==masked and np.array_equal(expected,applied),'prefix source rule differs')
    return dict(trace=trace,reset_observation_sha256=original['reset_observation_sha256']),size


def evaluate_dataset(cfg,stage,*,model_loader,initial_loader,adapter_factory,predictor,weight_checker,source_loader,destination):
    destination=Path(destination);p.require(not destination.exists(),'new postgrasp evaluation output required');destination.mkdir(parents=True)
    ledger=ComputeLedger(p.caps(cfg,stage),seconds=cfg[stage+'_wall_seconds_max']);jobs=p.problems(cfg,stage)
    sources={};records=[];warmups=[];weights=[];access=None;active=None;buffer=None;job=None;adapter=None
    prefix_refs={};reset_refs={}
    def save_buffer(suffix):
        path=destination/(job['problem_id']+'-'+suffix+'.npz')
        arrays={k:np.stack(buffer[k]) for k in p.SHAPES}
        arrays['actions']=np.asarray(buffer['actions'],np.float32).reshape(-1,7)
        for key,dtype in [('rewards',np.float64),('terminated',np.bool_),('truncated',np.bool_)]:arrays[key]=np.asarray(buffer[key],dtype)
        with path.open('xb') as handle:np.savez_compressed(handle,**arrays)
        return p.pin(path)
    def begin_observation():
        ledger.begin('observations');ledger.begin('rgb_frames',2);ledger.begin('raw_rgb_bytes',2*128*128*3)
    def observe(obs,*,kind,index,step,reference=None,outcome=None):
        summary=p.previous.describe(obs,reference)
        entry=dict(problem_id=job['problem_id'],kind=kind,initial_state_index=index,step=step,**summary,outcome=outcome)
        if kind=='warmup':
            path=destination/f"{job['problem_id']}-reset-{index:02d}.npz"
            with path.open('xb') as handle:np.savez_compressed(handle,**obs)
            entry['observation']=p.pin(path);warmups.append(entry)
        else:
            for key in p.SHAPES:buffer[key].append(obs[key].copy())
        ledger.finish('observations');ledger.finish('rgb_frames',2);ledger.finish('raw_rgb_bytes',2*128*128*3)
        with (destination/'observations.jsonl').open('a') as handle:handle.write(json.dumps(entry,allow_nan=False)+'\n')
        p.require(all(summary['state_exact'].values()),'source prefix public state differs')
        return summary['observation_sha256']
    try:
        if stage=='handoff':
            for source in cfg['handoff_sources']:
                size=Path(source['source']['path']).stat().st_size;coordinates=25*source['anchor_step']+9
                ledger.begin('source_episode_bytes',size);ledger.begin('source_scalar_projections',coordinates)
                original,actual=ledger.call('source_episode_parses',source_loader,source)
                p.require(actual==size,'source prefix byte count changed')
                ledger.finish('source_episode_bytes',size);ledger.finish('source_scalar_projections',coordinates);sources[source['source_id']]=original
        models={}
        for seed in p.SEEDS:
            for arm in p.ARMS:
                model=model_loader(seed,arm,ledger);models[seed,arm]=model
                weights.append(ledger.call('model_weight_checks',weight_checker,model,seed,arm))
        states,access=initial_loader(ledger);p.previous.check_access(access,{**cfg,'initial_indices':list(range(19 if stage=='handoff' else 20))},states)
        p.write_new(destination/'initial-access.json',access)
        adapter_key=None
        for job in jobs:
            active=dict(problem_id=job['problem_id'],step=0,kind='construction')
            key=(job['seed'],job['controller']);new_adapter=stage=='handoff' or adapter_key!=key
            if new_adapter:
                if adapter is not None:adapter.close()
                adapter=ledger.call('adapters',adapter_factory,states.copy());adapter_key=key
            model=models[key];buffer={k:[] for k in [*p.SHAPES,'actions','rewards','terminated','truncated']}
            native=adapter.environment.step;inside_reset=False;zeros=0;pending=None;used=False
            def native_step(command):
                nonlocal zeros,used
                command=np.asarray(command)
                if inside_reset:
                    p.require(zeros<5 and command.dtype==np.float32 and np.array_equal(command,np.zeros(7,np.float32)),'five stabilization zeros required')
                    zeros+=1;ledger.begin('zero_steps')
                else:
                    p.require(pending is not None and not used and command.dtype==np.float32 and np.array_equal(command,pending),'command or native-call count differs')
                    used=True
                value=ledger.call('native_steps',native,command)
                if inside_reset:ledger.finish('zero_steps')
                return value
            adapter.environment.step=native_step
            try:
                anchor=job['anchor_step'];target=job['initial_state_index'];original=sources[job['source']['source_id']] if anchor else None
                reset_indices=range(target+1) if stage=='handoff' else [target];ledger.begin('episodes')
                for index in reset_indices:
                    kind='target_reset' if index==target else 'warmup';zeros=0;inside_reset=True;begin_observation()
                    active=dict(problem_id=job['problem_id'],step=0,kind=kind,index=index)
                    try:observation,_=ledger.call('resets',adapter.reset,initial_state_index=index)
                    finally:inside_reset=False
                    p.require(zeros==5,'stabilization count differs')
                    digest=observe(observation,kind=kind,index=index,step=0,reference=original['trace'][0] if kind=='target_reset' and original else None)
                reset_digest=digest
                if original:p.require(reset_digest==original['reset_observation_sha256'],'source target reset digest differs')
                ref_key=job['source']['source_id'] if anchor else (job['seed'],target)
                p.require(ref_key not in reset_refs or reset_refs[ref_key]==reset_digest,'current pair reset digest differs');reset_refs.setdefault(ref_key,reset_digest)
                digests=[reset_digest];context=None;warm_predictions=[];control_predictions=[];suffix_steps=0;terminal=False
                for step in range(1,301):
                    active=dict(problem_id=job['problem_id'],step=step,kind='prefix' if step<=anchor else 'control')
                    if step<=anchor:
                        if step>=anchor-8:
                            ignored,context=ledger.call('warm_forward',predictor,model,observation,context,ledger)
                            warm_predictions.append(dict(observation_step=step-1,prediction=np.asarray(ignored).tolist(),spatial_entropy=ledger.last_prediction_entropy))
                        action=np.asarray(original['trace'][step]['applied_action'],np.float32)
                        p.require(action.astype(float).tolist()==original['trace'][step]['applied_action'],'prefix command not exact float32')
                    else:
                        if step==anchor+1 and anchor:
                            p.require(ref_key not in prefix_refs or prefix_refs[ref_key]==digests,'current pair prefix RGB/state digests differ');prefix_refs.setdefault(ref_key,list(digests))
                        action,context=ledger.call('policy_forward',predictor,model,observation,context,ledger);action=np.asarray(action,np.float32)
                        control_predictions.append(dict(observation_step=step-1,spatial_entropy=ledger.last_prediction_entropy))
                        suffix_steps+=1
                    p.require(action.shape==(7,) and np.isfinite(action).all() and np.abs(action).max()<=1,'invalid control command')
                    active['applied_action']=action.astype(float).tolist();pending=action.copy();used=False;begin_observation()
                    observation,reward,terminated,truncated,info=ledger.call('prefix_actions' if step<=anchor else 'policy_actions',adapter.step,action.copy())
                    p.require(used and np.isfinite(reward),'missing native command/nonfinite reward')
                    buffer['actions'].append(action.copy());buffer['rewards'].append(float(reward));buffer['terminated'].append(bool(terminated));buffer['truncated'].append(bool(truncated))
                    outcome=dict(reward=float(reward),terminated=bool(terminated),truncated=bool(truncated),success=bool(info['success']),terminal_reason=info['terminal_reason'])
                    digests.append(observe(observation,kind='prefix' if step<=anchor else 'control',index=target,step=step,
                        reference=original['trace'][step] if step<=anchor else None,outcome=outcome))
                    p.require(bool(terminated)==outcome['success'] and bool(truncated)==(step==300 and not terminated),'native endpoint flags differ')
                    p.require(outcome['terminal_reason']==('success' if terminated else 'time_limit' if truncated else None),'native terminal reason differs')
                    if step<=anchor:p.require(not terminated and not truncated,'source prefix terminates before handoff')
                    terminal=bool(terminated or truncated)
                    if terminal:break
                p.require(terminal and suffix_steps>0,'complete endpoint required');ledger.finish('episodes')
                frames=save_buffer('episode')
                records.append(dict(**job,frames=frames,steps=step,controlled_steps=suffix_steps,success=outcome['success'],
                    terminal_reason=outcome['terminal_reason'],reward_sum=sum(buffer['rewards']),warm_predictions=warm_predictions,control_predictions=control_predictions,
                    reset_observation_sha256=reset_digest,observation_sha256=digests,handoff_observation_sha256=digests[anchor],
                    initial_row_sha256=access['selected_row_sha256'][str(target)]))
                buffer=None
                print(json.dumps(dict(event='postgrasp_episode_complete',stage=stage,problem_id=job['problem_id'],success=outcome['success'],steps=step)),flush=True)
            finally:
                adapter.environment.step=native
                if stage=='handoff':adapter.close();adapter=None
        if adapter is not None:adapter.close();adapter=None
        for key,model in models.items():weights.append(ledger.call('model_weight_checks',weight_checker,model,*key))
        ledger.check_time()
        result=dict(status='postgrasp_'+stage+'_complete_pending_audit',formal_result=False,stage=stage,episodes=records,warmups=warmups,
            weights=weights,initial_access=p.pin(destination/'initial-access.json'),journal=p.pin(destination/'observations.jsonl'),
            decision=p.decision(records,stage),ledger=ledger.snapshot(),no_automatic_retry=True)
        p.write_new(destination/'result.json',result);return result
    except BaseException as error:
        partial=save_buffer('partial') if buffer is not None and buffer['joint_states'] else None
        if adapter is not None:adapter.close()
        p.write_new(destination/'failure.json',dict(status='technical_postgrasp_evaluation_failure',error=repr(error),active=active,
            completed=records,initial_access=access,partial_observations=partial,warmups=warmups,ledger=ledger.snapshot(),no_automatic_retry=True));raise


def evaluate(config,binding,stage):
    import torch
    from src.environments.libero_initial_state_reader import load_initial_state_rows
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    cfg,_=p.preflight(config,binding,stage);check_runtime(cfg,stage);device,gpu=runtime()
    base=Path(cfg['output']);training=json.loads((base/'train/training.json').read_text())
    endpoints={(r['seed'],r['controller']):r for r in training['models']}
    def loader(seed,arm,ledger):
        endpoint=endpoints[seed,arm];item=endpoint['checkpoint']
        p.require(ledger.call('checkpoint_sha',p.pin,item['path'])=={k:item[k] for k in ['path','sha256']},'new checkpoint changed')
        state=ledger.call('checkpoint_load',torch.load,item['path'],map_location='cpu',weights_only=True)
        model=ledger.call('model_create',p.make_policy,cfg['policy'],arm=arm,seed=seed)
        model.load_state_dict(state['state_dict'],strict=True);model.to(device).eval().requires_grad_(False);model.compute_guard=ledger.call
        return model
    def weights(model,seed,arm):
        digest=tensor_hash(model.state_dict());p.require(digest==endpoints[seed,arm]['checkpoint']['weight_hash']
            and all(not v.requires_grad and v.grad is None for v in model.parameters()),'controller weights changed')
        return dict(seed=seed,controller=arm,weight_hash=digest)
    def predictor(model,obs,context,ledger):
        image=lambda key:torch.from_numpy(np.ascontiguousarray(obs[key])).permute(2,0,1).unsqueeze(0).to(device)
        prop=lambda key:torch.from_numpy(np.ascontiguousarray(obs[key])).unsqueeze(0).to(device)
        rows=min(model.window,1+(0 if context is None else context.shape[1]));ledger.begin('temporal_rows',rows)
        with torch.inference_mode():
            output,new_context,actual=model.forward_window_step(image('agentview_rgb'),image('eye_in_hand_rgb'),prop('joint_states'),prop('gripper_states'),context)
        p.require(actual==rows,'bounded history row count differs');ledger.finish('temporal_rows',rows)
        ledger.last_prediction_entropy=ledger.call('entropy_evaluation_summaries',model.entropy_summary)
        return output[0].cpu().numpy().copy(),new_context
    def initial(ledger):
        indices=list(range(19 if stage=='handoff' else 20));item=cfg['initial_bank']
        def decoded(kind,rows):(ledger.begin if kind=='attempted' else ledger.finish)('numeric_rows',len(rows))
        return ledger.call('initial_row_loads',load_initial_state_rows,item['path'],item,indices,authorized_indices=indices,on_decode=decoded)
    def adapter(states):
        random.seed(20261022);np.random.seed(20261022);torch.manual_seed(20261022)
        return _build_injected_adapter(suite_name='libero_spatial',task_id=7,seed=20261022,image_size=128,
            max_episode_steps=300,stabilization_steps=5,initial_states=states)
    result=evaluate_dataset(cfg,stage,model_loader=loader,initial_loader=initial,adapter_factory=adapter,predictor=predictor,
        weight_checker=weights,source_loader=load_prefix,destination=base/stage)
    p.write_new(base/stage/'execution.json',dict(science=p.pin(config),binding=p.pin(binding),result=p.pin(base/stage/'result.json'),gpu=gpu))
    return dict(status=result['status'],decision=result['decision'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--binding',type=Path,required=True)
    parser.add_argument('--stage',choices=['train','handoff','full'],required=True);args=parser.parse_args()
    print(json.dumps(train(args.config,args.binding) if args.stage=='train' else evaluate(args.config,args.binding,args.stage)))
