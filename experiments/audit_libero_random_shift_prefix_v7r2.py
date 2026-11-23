"""Approved segmented prefix gate with unchanged v7 GPU0 paired controllers."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments import libero_random_shift_prefix_execution_v7r2 as p
from experiments import audit_libero_random_shift_v7 as original
from experiments.audit_libero_random_shift_v7 import audit_entropy, scalar_decision
from experiments.audit_libero_flip_replay import independent_summary
import numpy as np


def independent_pair_record(reference,current,step,anchor):
    # Independent byte comparisons and NumPy nonzero/reduction; no production gate calls.
    for key in ['joint_states','gripper_states']:
        p.require(reference[key][step].tobytes()==current[key][step].tobytes(),'independent public pair state differs')
    if step:
        for key in ['actions','rewards','terminated','truncated']:
            p.require(reference[key][step-1].tobytes()==current[key][step-1].tobytes(),'independent pair action/outcome differs')
    exact=(step==0 or anchor-step<=9)
    result=dict(step=step,mode='strict' if exact else 'bounded_unread',cameras={})
    for key in ['agentview_rgb','eye_in_hand_rgb']:
        delta=np.subtract(current[key][step],reference[key][step],dtype=np.int16)
        locations=np.nonzero(delta);channels=len(locations[0]);pixels=int(np.count_nonzero(np.count_nonzero(delta,axis=2)))
        maximum=int(np.max(np.abs(delta)))
        p.require(maximum==0 if exact else maximum<=1 and pixels<=16,'independent segmented RGB gate exceeded')
        result['cameras'][key]=dict(maximum_absolute_channel_difference=maximum,differing_pixels=pixels,
            differing_channels=channels,coordinates=[[int(y),int(x),int(c),int(delta[y,x,c])] for y,x,c in zip(*locations)])
    return result


def audit_evaluation(cfg,stage,result,*,source_loader,training):
    p.require(result['status']=='postgrasp_'+stage+'_complete_pending_audit' and result['stage']==stage and result['no_automatic_retry'] is True,'complete evaluation required')
    base=Path(cfg['output'])/stage;planned=p.problems(cfg,stage);rows=result['episodes'];caps=p.caps(cfg,stage)
    p.require([r['problem_id'] for r in rows]==[r['problem_id'] for r in planned],'evaluation coverage/order differs')
    sources={};byte_count=0
    if stage=='handoff':
        for source in cfg['handoff_sources']:
            size=Path(source['source']['path']).stat().st_size;p.require(len(sources)+1<=22 and byte_count+size<=caps['source_episode_bytes'],'audit input read cap exceeded')
            original,amount=source_loader(source);p.require(size==amount,'audit source bytes differ');byte_count+=amount;sources[source['source_id']]=original
    for key in ['initial_access','journal']:p.require(p.pin(result[key]['path'])==result[key] and Path(result[key]['path']).parent==base,'evaluation receipt changed')
    access=json.loads(Path(result['initial_access']['path']).read_text());p.previous.check_access(access,{**cfg,'initial_indices':list(range(19 if stage=='handoff' else 20))})
    journal=[json.loads(line) for line in Path(result['journal']['path']).read_text().splitlines()]
    warm_index={(r['problem_id'],r['initial_state_index']):r for r in result['warmups']};p.require(len(warm_index)==len(result['warmups']),'duplicate warmup')
    events=[];warmups=[];archives=set();reset_refs={};prefix_refs={};prefix_packets={};prefix_checks=[];render_warnings=[];checks=0;controls=total_steps=temporal=0
    for planned,row in zip(planned,rows):
        for key,value in planned.items():p.require(row[key]==value,'evaluation identity differs: '+key)
        n=row['steps'];a=row['anchor_step'];target=row['initial_state_index'];identity=row['problem_id']
        p.require(type(n) is int and a<n<=300 and type(row['success']) is bool and row['controlled_steps']==n-a,'invalid episode length/success')
        controls+=n-a;total_steps+=n;window=cfg['windows'][row['controller']];temporal+=sum(min(i,window) for i in range(1,(9 if a else 0)+n-a+1))
        original=sources[row['source']['source_id']] if a else None
        for i in range(target if stage=='handoff' else 0):
            warm=warm_index[identity,i];item=warm['observation'];name=f'{identity}-reset-{i:02d}.npz';archives.add(name)
            p.require(Path(item['path'])==base/name and p.pin(item['path'])==item,'warmup archive changed')
            with np.load(item['path'],allow_pickle=False) as archive:
                p.require(len(archive.files)==4 and set(archive.files)==set(p.SHAPES),'warmup schema differs');obs={k:archive[k] for k in archive.files}
            entry=dict(problem_id=identity,kind='warmup',initial_state_index=i,step=0,**independent_summary(obs),outcome=None,observation=item)
            p.require(warm==entry,'independent warmup differs');events.append(entry);warmups.append(entry)
        item=row['frames'];name=identity+'-episode.npz';archives.add(name)
        p.require(Path(item['path'])==base/name and p.pin(item['path'])==item,'episode archive changed')
        with np.load(item['path'],allow_pickle=False) as archive:
            p.require(len(archive.files)==8 and set(archive.files)=={*p.SHAPES,'actions','rewards','terminated','truncated'},'episode archive schema differs')
            arrays={k:archive[k] for k in archive.files}
        for key,shape in p.SHAPES.items():p.require(arrays[key].shape==(n+1,*shape),'episode dimensions differ')
        p.require(arrays['actions'].shape==(n,7) and arrays['actions'].dtype==np.float32 and np.isfinite(arrays['actions']).all()
            and np.abs(arrays['actions']).max()<=1,'control commands invalid')
        for key,dtype in [('rewards',np.float64),('terminated',np.bool_),('truncated',np.bool_)]:p.require(arrays[key].shape==(n,) and arrays[key].dtype==dtype and np.isfinite(arrays[key]).all(),'endpoint array schema differs')
        digests=[]
        for i in range(n+1):
            summary=independent_summary({k:arrays[k][i] for k in p.SHAPES},original['trace'][i] if a and i<=a else None)
            p.require(all(summary['state_exact'].values()),'independent source prefix state differs');digests.append(summary['observation_sha256']);outcome=None
            if i:
                if i<=a:p.require(all(float(v)==x for v,x in zip(arrays['actions'][i-1],original['trace'][i]['applied_action'])),'independent prefix command differs')
                end=i==n;success=end and row['success'];terminated=bool(arrays['terminated'][i-1]);truncated=bool(arrays['truncated'][i-1])
                p.require(terminated==success and truncated==(end and not success) and (row['success'] or n==300),'native endpoint not at success or300')
                outcome=dict(reward=float(arrays['rewards'][i-1]),terminated=terminated,truncated=truncated,success=success,
                    terminal_reason=('success' if success else 'time_limit') if end else None)
            events.append(dict(problem_id=identity,kind='target_reset' if i==0 else 'prefix' if i<=a else 'control',initial_state_index=target,step=i,**summary,outcome=outcome));checks+=14
        p.require(row['observation_sha256']==digests and row['reset_observation_sha256']==digests[0]
            and row['handoff_observation_sha256']==digests[a] and row['reward_sum']==sum(arrays['rewards'].tolist())
            and row['terminal_reason']==('success' if row['success'] else 'time_limit')
            and row['initial_row_sha256']==access['selected_row_sha256'][str(target)],'episode digest/outcome/initial-row identity differs')
        if a:p.require(digests[0]==original['reset_observation_sha256'],'source target reset differs')
        pair_key=row['source']['source_id'] if a else (row['seed'],target)
        p.require(pair_key not in reset_refs or reset_refs[pair_key]==digests[0],'current pair reset differs');reset_refs.setdefault(pair_key,digests[0])
        if a:
            if row['controller']==p.ARMS[0]:
                prefix_packets[pair_key]={k:v[:a+1].copy() if k in p.SHAPES else v[:a].copy() for k,v in arrays.items()}
            else:
                ref=prefix_packets.pop(pair_key)
                for frame in range(a+1):
                    record=independent_pair_record(ref,arrays,frame,a)
                    record=dict(source_id=pair_key,controller=row['controller'],**record);prefix_checks.append(record)
                    if any(v['differing_pixels'] for v in record['cameras'].values()):render_warnings.append(record)
        controlled=row['control_predictions']
        p.require([v['observation_step'] for v in controlled]==list(range(a,n)),'control entropy observation alignment differs')
        for entry in row['warm_predictions']+controlled:
            audit_entropy(entry['spatial_entropy'],1)
        checks+=len(row['warm_predictions'])+len(controlled)
        warm=row['warm_predictions'];p.require([r['observation_step'] for r in warm]==(list(range(a-9,a)) if a else []),'history warmup accesses wrong observations')
        p.require(all(len(r['prediction'])==7 and all(math.isfinite(x) and abs(x)<=1 for x in r['prediction']) for r in warm),'history warmup output malformed')
    p.require(not prefix_packets and result['prefix_gate_policy']==cfg['prefix_gate'] and result['prefix_gate_checks']==prefix_checks and result['render_warnings']==render_warnings,'independent segmented prefix gate differs')
    p.require(events==journal and warmups==result['warmups'] and {f.name for f in base.glob('*.npz')}==archives,'journal/archive/warmup coverage differs')
    expected_weights=[dict(seed=r['seed'],controller=r['controller'],weight_hash=r['checkpoint']['weight_hash']) for r in training['models']]
    p.require(result['weights']==expected_weights*2,'weights before/after differ from500 endpoints')
    observed=caps['resets']+total_steps
    actual={**caps,'source_episode_bytes':byte_count,'policy_actions':controls,'policy_forward':controls,
        'frozen_encoder':2*(caps['warm_forward']+controls),'temporal_rows':temporal,
        'native_steps':caps['prefix_actions']+controls+caps['zero_steps'],'observations':observed,'rgb_frames':2*observed,'raw_rgb_bytes':observed*2*128*128*3}
    flat=sum(v['steps']-v['anchor_step']+(9 if stage=='handoff' else 0) for v in rows if v['controller']==p.ARMS[0])
    spatial=sum(v['steps']-v['anchor_step']+(9 if stage=='handoff' else 0) for v in rows if v['controller']==p.ARMS[1])
    heatmaps=(flat+spatial)*2*256
    actual.update(spatial_readout=2*(flat+spatial),spatial_image_rows=2*(flat+spatial),
        spatial_heatmaps=heatmaps,spatial_probability_values=16*heatmaps,spatial_coordinate_values=2*heatmaps,spatial_entropy_values=heatmaps,
        entropy_evaluation_summaries=flat+spatial,zero_xyz_coordinate_writes=3*(flat+spatial),action_output_values=7*(flat+spatial),
        spatial_readout_control=2*flat,spatial_readout_candidate=2*spatial)
    ledger=result['ledger'];p.require(ledger['caps']==caps and 0<=ledger['elapsed_seconds']<=cfg[stage+'_wall_seconds_max'],'evaluation time/scope differs')
    for key,value in actual.items():p.require(value<=caps[key] and ledger['counts'][key]==dict(attempted=value,completed=value),'independent actual count differs: '+key)
    decision=scalar_decision(rows,stage);p.require(result['decision']==decision,'independent decision differs')
    return dict(status='passed_independent_postgrasp_'+stage+'_audit',stage=stage,episodes=len(rows),checks=checks,
        decision=decision,actual=actual,new_native_steps=0,model_reads=0,policy_forwards=0,initial_bank_reads=0,source_episode_parses=len(sources),prefix_pair_comparisons=len(prefix_checks),render_warning_frames=len(render_warnings),render_warnings=render_warnings)


def audit(config, binding, stage):
    cfg, manifest, _ = p.preflight(config, binding, stage)
    base = Path(cfg['output']) / stage
    try:
        result = json.loads((base / 'result.json').read_text())
        execution = json.loads((base / 'execution.json').read_text())
        p.require(execution == dict(config=p.pin(config), binding=p.pin(binding), original_science=manifest['original_science'],
            training_completion=manifest['training_completion'], result=p.pin(base / 'result.json'),
            gpu=execution['gpu'], physical_gpu=0, GPU_UUID=manifest['GPU_UUID'],
            numerical=dict(float32=True, AMP=False, TF32=False, deterministic=True, cpu_threads=1, interop_threads=1)),
            'GPU0 evaluation execution provenance differs')
        gpu = execution['gpu']['target_gpu']
        p.require(gpu[0] == '0' and gpu[1] == manifest['GPU_UUID'] and int(gpu[3]) <= 512 and int(gpu[4]) <= 5
            and not any(manifest['GPU_UUID'] in line for line in execution['gpu']['compute_processes_before_run'].splitlines()),
            'GPU0 resource admission differs')
        training = json.loads(Path(manifest['training']['path']).read_text())
        proof = audit_evaluation(cfg, stage, result, source_loader=original.independent_prefix, training=training)
        proof.update(config=p.pin(config), binding=p.pin(binding), result=p.pin(base / 'result.json'),
            original_science=manifest['original_science'], training_completion=manifest['training_completion'])
        p.write_new(base / 'independent-audit.json', proof)
        p.write_new(base / 'completion.json', dict(status='complete_audited_postgrasp_' + stage,
            audit=p.pin(base / 'independent-audit.json'), result=p.pin(base / 'result.json'), decision=proof['decision']))
        return {k: v for k, v in proof.items() if k not in ['actual']}
    except BaseException as error:
        p.write_new(base / 'audit-failure.json', dict(status='technical_gpu0_evaluation_audit_failure', error=repr(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--stage', choices=['handoff', 'full'], required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config, args.binding, args.stage)))
