"""Approved segmented prefix gate with unchanged v7 GPU0 paired controllers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

from experiments import libero_random_shift_prefix_execution_v7r2 as p
from experiments import run_libero_random_shift_v7 as original
from experiments.run_libero_random_shift_gpu0_v7 import runtime
from experiments.libero_random_shift_execution_v7 import ComputeLedger
from experiments.libero_random_shift_prefix_gate_v7r2 import compare as compare_prefix, warning as prefix_warning
from experiments.run_libero_eef_xyz_control import check_runtime
from experiments.run_libero_pretrained_vision_control import tensor_hash

load_prefix = original.load_prefix


def evaluate_dataset(cfg,stage,*,model_loader,initial_loader,adapter_factory,predictor,weight_checker,source_loader,destination):
    destination=Path(destination);p.require(not destination.exists(),'new postgrasp evaluation output required');destination.mkdir(parents=True)
    ledger=ComputeLedger(p.caps(cfg,stage),seconds=cfg[stage+'_wall_seconds_max']);jobs=p.problems(cfg,stage)
    sources={};records=[];warmups=[];weights=[];access=None;active=None;buffer=None;job=None;adapter=None
    prefix_refs={};reset_refs={};prefix_packets={};prefix_checks=[];render_warnings=[]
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
        if stage=='handoff' and kind!='warmup' and step<=anchor:
            source_id=job['source']['source_id']
            packet={**{key:obs[key] for key in p.SHAPES},'outcome':outcome,
                'action':buffer['actions'][-1] if step else None}
            if job['controller']==p.ARMS[0]:
                size=sum(obs[key].nbytes for key in p.SHAPES)
                ledger.begin('prefix_reference_frames');ledger.begin('prefix_reference_bytes',size)
                saved={**{key:obs[key].copy() for key in p.SHAPES},'outcome':outcome.copy() if outcome else None,
                    'action':packet['action'].copy() if step else None}
                for value in saved.values():
                    if isinstance(value,np.ndarray):value.setflags(write=False)
                prefix_packets.setdefault(source_id,[]).append(saved)
                ledger.finish('prefix_reference_frames');ledger.finish('prefix_reference_bytes',size)
            else:
                p.require(source_id in prefix_packets and len(prefix_packets[source_id])==anchor+1,'complete current control prefix required')
                record=ledger.call('prefix_pair_comparisons',compare_prefix,prefix_packets[source_id][step],packet,step=step,anchor=anchor)
                record=dict(source_id=source_id,controller=job['controller'],**record);prefix_checks.append(record)
                if prefix_warning(record):
                    render_warnings.append(record)
                    print(json.dumps(dict(event='bounded_unread_prefix_RGB_warning',**record)),flush=True)
                if step==anchor:del prefix_packets[source_id]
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
                            p.require(job['controller']==p.ARMS[0] or ref_key not in prefix_packets,'pair prefix gate incomplete')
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
            decision=p.decision(records,stage),ledger=ledger.snapshot(),no_automatic_retry=True,
            prefix_gate_policy=cfg['prefix_gate'],prefix_gate_checks=prefix_checks,render_warnings=render_warnings)
        p.write_new(destination/'result.json',result);return result
    except BaseException as error:
        partial=save_buffer('partial') if buffer is not None and buffer['joint_states'] else None
        if adapter is not None:adapter.close()
        p.write_new(destination/'failure.json',dict(status='technical_postgrasp_evaluation_failure',error=repr(error),active=active,
            completed=records,initial_access=access,partial_observations=partial,warmups=warmups,ledger=ledger.snapshot(),no_automatic_retry=True,
            prefix_gate_policy=cfg['prefix_gate'],prefix_gate_checks=prefix_checks,render_warnings=render_warnings));raise


def evaluate(config, binding, stage):
    import torch
    from src.environments.libero_initial_state_reader import load_initial_state_rows
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    cfg, manifest, _ = p.preflight(config, binding, stage)
    check_runtime(cfg, stage)
    device, gpu = runtime(manifest)
    Path(cfg['output']).mkdir(parents=True,exist_ok=True)
    p.write_new(Path(cfg['output'])/(stage+'-runtime.json'),dict(config=p.pin(config),binding=p.pin(binding),gpu=gpu,physical_gpu=0,GPU_UUID=manifest['GPU_UUID']))
    training = json.loads(Path(manifest['training']['path']).read_text())
    endpoints = {(r['seed'], r['controller']): r for r in training['models']}

    def loader(seed, arm, ledger):
        endpoint = endpoints[seed, arm]
        item = endpoint['checkpoint']
        p.require(ledger.call('checkpoint_sha', p.pin, item['path']) == {k: item[k] for k in ['path', 'sha256']}, 'original checkpoint changed')
        state = ledger.call('checkpoint_load', torch.load, item['path'], map_location='cpu', weights_only=True)
        model = ledger.call('model_create', p.make_policy, cfg['policy'], arm=arm, seed=seed)
        model.load_state_dict(state['state_dict'], strict=True)
        model.to(device).eval().requires_grad_(False)
        model.compute_guard = ledger.call
        return model

    def weights(model, seed, arm):
        digest = tensor_hash(model.state_dict())
        p.require(digest == endpoints[seed, arm]['checkpoint']['weight_hash']
            and all(not v.requires_grad and v.grad is None for v in model.parameters()), 'controller weights changed')
        return dict(seed=seed, controller=arm, weight_hash=digest)

    def predictor(model, obs, context, ledger):
        image = lambda key: torch.from_numpy(np.ascontiguousarray(obs[key])).permute(2, 0, 1).unsqueeze(0).to(device)
        prop = lambda key: torch.from_numpy(np.ascontiguousarray(obs[key])).unsqueeze(0).to(device)
        rows = min(model.window, 1 + (0 if context is None else context.shape[1]))
        ledger.begin('temporal_rows', rows)
        with torch.inference_mode():
            output, new_context, actual = model.forward_window_step(image('agentview_rgb'), image('eye_in_hand_rgb'),
                prop('joint_states'), prop('gripper_states'), context)
        p.require(actual == rows, 'bounded history row count differs')
        ledger.finish('temporal_rows', rows)
        ledger.last_prediction_entropy = ledger.call('entropy_evaluation_summaries', model.entropy_summary)
        return output[0].cpu().numpy().copy(), new_context

    def initial(ledger):
        indices = list(range(19 if stage == 'handoff' else 20))
        item = cfg['initial_bank']
        def decoded(kind, rows):
            (ledger.begin if kind == 'attempted' else ledger.finish)('numeric_rows', len(rows))
        return ledger.call('initial_row_loads', load_initial_state_rows, item['path'], item, indices,
            authorized_indices=indices, on_decode=decoded)

    def adapter(states):
        random.seed(20261022)
        np.random.seed(20261022)
        torch.manual_seed(20261022)
        return _build_injected_adapter(suite_name='libero_spatial', task_id=7, seed=20261022, image_size=128,
            max_episode_steps=300, stabilization_steps=5, initial_states=states)

    base = Path(cfg['output']) / stage
    result = evaluate_dataset(cfg, stage, model_loader=loader, initial_loader=initial,
        adapter_factory=adapter, predictor=predictor, weight_checker=weights, source_loader=original.load_prefix, destination=base)
    p.write_new(base / 'execution.json', dict(config=p.pin(config), binding=p.pin(binding),
        original_science=manifest['original_science'], training_completion=manifest['training_completion'],
        result=p.pin(base / 'result.json'), gpu=gpu, physical_gpu=0, GPU_UUID=manifest['GPU_UUID'],
        numerical=dict(float32=True, AMP=False, TF32=False, deterministic=True, cpu_threads=1, interop_threads=1)))
    return dict(status=result['status'], decision=result['decision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--stage', choices=['handoff', 'full'], required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.config, args.binding, args.stage)))
