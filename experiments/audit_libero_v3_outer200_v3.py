"""Fresh CPU audit of new-seed replication; no source or initial reads."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_outer200_execution_v3 as e
from experiments.audit_libero_v3_source_abc import Checks,cache_check,checkpoint_check
from experiments.libero_action_component_audit_execution import zero_update_guard


def independent_schedule(seed, probe, caches, source):
    generator = torch.Generator(device='cpu')
    generator.manual_seed((seed+1000003+100000*probe) if source else (777+seed+10000*probe))
    result = []
    for _ in range(200 if source else 500):
        row = {}
        if source:
            for task in [t for t in e.science.SOURCES if t != probe]:
                for role in ['meta_support','meta_query']:
                    n = len(caches[(probe,task,role)]['windows'])
                    row[f'{task}:{role}'] = torch.randint(0,n,(8,),generator=generator,device='cpu').tolist()
        else:
            n = len(caches[(probe,probe,'meta_support')]['windows'])
            row['support'] = torch.randint(0,n,(8,),generator=generator,device='cpu').tolist()
        result.append(row)
    return result


def audit_telemetry(history, probe, seed, arm, c):
    """Recompute scalar arithmetic; no model forward or gradient reexecution."""
    counts = dict(support_events=0,support_clipped=0,outer_events=0,outer_clipped=0)
    task_keys = {'task_id','support_loss','query_loss','support_gradient_norm','query_gradient_norm',
        'task_gradient_norm','support_clip_applied','support_clip_scale','support_clip_triggered'}
    update_keys = {'tasks','preclip_mean_gradient_norm','outer_clip_scale','outer_clip_triggered',
        'task_gradient_rms_dispersion','extra_gradient_norm_reductions','cumulative_clipping',
        'support_clipping_frequency','outer_clipping_frequency'}
    is_B = arm == e.ARMS[1]
    def finite(value, name):
        c.require(type(value) is float and math.isfinite(value) and value >= 0, 'finite typed telemetry '+name)
    def scale_check(norm, scale, flag):
        finite(scale,'scale');c.require(0 < scale <= 1. and type(flag) is bool,'clip scalar/flag')
        expected = float(np.minimum(np.float32(1.), np.float32(1.)/(np.float32(norm)+np.float32(1e-6))))
        c.require(abs(expected-scale) <= 4*np.finfo(np.float32).eps,'FP32 clip scale arithmetic')
        c.equal(flag,scale<1.,'exact clipping trigger from stored actual scale')
    for update, receipt in enumerate(history):
        t = receipt['telemetry'];c.equal(set(t),update_keys,'update telemetry fields')
        c.equal([r['task_id'] for r in t['tasks']],[x for x in e.science.SOURCES if x != probe],'four task records in gradient order')
        for row in t['tasks']:
            c.equal(set(row),task_keys,'task telemetry fields');c.require(type(row['task_id']) is int,'typed telemetry task')
            for key in ['support_loss','query_loss','support_gradient_norm','query_gradient_norm','task_gradient_norm']:finite(row[key],key)
            c.require(type(row['support_clip_applied']) is bool and type(row['support_clip_triggered']) is bool,'typed support flags')
            c.equal(row['support_clip_applied'],is_B,'support clipping arm')
            if is_B:
                scale_check(row['support_gradient_norm'],row['support_clip_scale'],row['support_clip_triggered'])
                c.equal(row['task_gradient_norm'],row['query_gradient_norm'],'B task gradient is query gradient')
                counts['support_events'] += 1;counts['support_clipped'] += int(row['support_clip_triggered'])
            else:
                c.equal(row['support_clip_scale'],None,'C support never clipped');c.equal(row['support_clip_triggered'],False,'C clipping event absent')
        norm = t['preclip_mean_gradient_norm'];finite(norm,'outer norm')
        finite(receipt['outer_gradient_norm'],'receipt outer norm')
        c.equal(norm,receipt['outer_gradient_norm'],'same observed outer norm')
        scale_check(norm,t['outer_clip_scale'],t['outer_clip_triggered'])
        counts['outer_events'] += 1;counts['outer_clipped'] += int(t['outer_clip_triggered'])
        dispersion = math.sqrt(max(0.,sum(r['task_gradient_norm']**2 for r in t['tasks'])/4-norm**2))
        finite(t['task_gradient_rms_dispersion'],'dispersion');c.equal(t['task_gradient_rms_dispersion'],dispersion,'independent scalar task dispersion')
        c.require(type(t['extra_gradient_norm_reductions']) is int,'typed norm count')
        c.equal(t['extra_gradient_norm_reductions'],4 if is_B else 12,'observed extra norm count per4 tasks')
        c.equal(set(t['cumulative_clipping']),set(counts),'all clipping counters')
        c.require(all(type(x) is int for x in t['cumulative_clipping'].values()),'typed clipping counters')
        c.equal(t['cumulative_clipping'],counts,'independent cumulative clip events')
        c.equal(counts['outer_events'],update+1,'ordered200 telemetry records')
        support_frequency = counts['support_clipped']/counts['support_events'] if counts['support_events'] else None
        if support_frequency is not None:finite(t['support_clipping_frequency'],'support frequency')
        finite(t['outer_clipping_frequency'],'outer frequency')
        c.equal(t['support_clipping_frequency'],support_frequency,'independent support clipping frequency')
        c.equal(t['outer_clipping_frequency'],counts['outer_clipped']/counts['outer_events'],'independent outer clipping frequency')
    return counts


def ledger_check(value,expected,cfg,c):
    c.equal(value['caps'],e.caps(cfg),'constant-generator caps')
    c.equal(set(value['counts']),set(expected),'all actual counters present')
    for key,want in expected.items():
        count=value['counts'][key]
        c.require(set(count)=={'attempted','completed'} and all(type(count[k]) is int for k in count),
            'typed actual counters '+key)
        c.equal(value['counts'][key],dict(attempted=want,completed=want),'actual count '+key)
        c.require(type(want) is int and want<=value['caps'][key],'counter cap '+key)
    c.require(0<=value['elapsed_seconds']<=cfg['runtime']['training_and_cache_wall_seconds_max'],'training wall cap')


def audit_training(cfg,raw,profile,public,*,gate,expected_inputs):
    c=Checks();P=profile['policy_parameters']
    c.equal(raw['status'],e.TRAIN_STATUS,'full training completion')
    c.equal(raw['profile'],profile['name'],'real/human profile')
    c.equal(raw['policy_parameters'],P,'policy capacity');c.equal(raw['generator_parameters'],P,'source capacity')
    c.equal(raw['probe_query_allowed'],False,'probe query sealed');c.equal(raw['no_automatic_retry'],True,'single execution')
    c.equal(raw['denied_payloads'],[],'no denied payload in complete run')
    for row in raw['folds']+raw['sources']+raw['targets']+raw['initial_cohorts']:
        c.require(type(row['probe']) is int and row['probe'] in [0,1],'typed probe identity')
        if 'seed' in row:c.require(type(row['seed']) is int and row['seed'] in e.SEEDS,'typed seed identity')
    c.equal([x['probe'] for x in raw['folds']],[0,1],'two folds')
    caches={};events=[];items=encoder=0
    for fold in raw['folds']:
        probe=fold['probe'];source=[t for t in e.science.SOURCES if t!=probe]
        order=[(t,r) for t in source for r in ['meta_support','meta_query']]+[(probe,'meta_support')]
        c.equal([(x['task'],x['role']) for x in fold['caches']],order,'source-before-probe cache order')
        for row in fold['caches']:
            cache_check(row,cfg,c);caches[(probe,row['task'],row['role'])]=row
            c.equal(row['source'],expected_inputs['sources'][str(row['task'])],'declared source')
            items+=len(row['windows']);encoder+=2*math.ceil(len(row['windows'])/8)
        total=sum(x['payload_bytes'] for x in fold['caches']);c.equal(total,fold['peak_cache_bytes'],'cache byte total')
        c.require(total<=cfg['runtime']['feature_cache_limit_bytes'],'cache memory cap')
        events.extend(dict(event='cache_admitted',probe=probe,task=t,role=r) for t,r in order[:8])
        events.extend(dict(event='source200_complete',probe=probe,seed=s,arm=a) for s in e.SEEDS for a in e.ARMS[1:])
        events.append(dict(event='cache_admitted',probe=probe,task=probe,role='meta_support'))
        events.extend(dict(event='target500_complete',probe=probe,seed=s,arm=a) for s in e.SEEDS for a in e.ARMS)
    c.equal(raw['events'],events,'all source200 precede probe support SHA/open')
    source_ids=[(p,s,a) for p in [0,1] for s in e.SEEDS for a in e.ARMS[1:]]
    target_ids=[(p,s,a) for p in [0,1] for s in e.SEEDS for a in e.ARMS]
    c.equal([(x['probe'],x['seed'],x['arm']) for x in raw['sources']],source_ids,'12 last200')
    c.equal([(x['probe'],x['seed'],x['arm']) for x in raw['targets']],target_ids,'18 last500')
    c.equal([(x['probe'],x['seed']) for x in raw['initial_cohorts']],[(p,s) for p in [0,1] for s in e.SEEDS],'six initial tensor sets')
    trace=[]
    for probe in [0,1]:
        for seed in e.SEEDS:
            for arm in e.ARMS[1:]:
                for update in range(200):
                    identity=dict(kind='source',probe=probe,seed=seed,arm=arm,update=update)
                    for task in [t for t in e.science.SOURCES if t!=probe]:
                        trace.extend(dict(**identity,operation='source_data_gradients',task=task,coordinates=P) for _ in range(2))
                        trace.append(dict(**identity,operation='identity_pullback',task=task,coordinates=P))
                    trace.append(dict(**identity,operation='source_outer',coordinates=P))
        trace.extend(dict(kind='target',probe=probe,seed=s,arm=a,update=u,operation='target_updates',coordinates=P)
            for s in e.SEEDS for a in e.ARMS for u in range(500))
    c.equal(raw['autograd_trace'],trace,'observed gradients/identity/Adam trace; no VJP')
    for probe in [0,1]:
        for seed in e.SEEDS:
            generators=profile['factory'](seed,public)
            pairing=next(x for x in raw['initial_cohorts'] if (x['probe'],x['seed'])==(probe,seed))
            hashes={a:e.tensor_hash(g.state_dict()) for a,g in generators.items()}
            c.equal(len(set(hashes.values())),1,'fresh ABC initial bytes');c.equal(pairing['hashes'],hashes,'primary ABC initial hashes')
            schemas={a:[(n,str(p.dtype),list(p.shape)) for n,p in g.generator_route()] for a,g in generators.items()}
            c.equal(schemas[e.ARMS[0]],schemas[e.ARMS[1]],'AB source schema');c.equal(schemas[e.ARMS[0]],schemas[e.ARMS[2]],'AC source schema')
            c.equal(pairing['schema_sha256'],e.json_hash(schemas[e.ARMS[0]]),'schema digest');c.equal(pairing['independent_storage'],True,'initial storage isolation')
            sources={}
            for arm in e.ARMS[1:]:
                row=next(x for x in raw['sources'] if (x['probe'],x['seed'],x['arm'])==(probe,seed,arm))
                plan=independent_schedule(seed,probe,caches,True)
                c.equal(row['batch_plan'],plan,'source paired batches');c.equal(row['batch_hash'],e.json_hash(plan),'source batch digest')
                c.equal(row['updates'],200,'source actual200');c.equal(len(row['history']),200,'source history200')
                for item in row['history']:
                    for key,value in dict(arm=arm,source_spi_count=4,generator_optimizer_updates=1,data_gradient_calls=8,
                        generator_vjp_calls=0,identity_pullbacks=4,disposable_policy_sgd_updates=4*int(arm==e.ARMS[1])).items():
                        c.require(type(item[key]) is type(value),'typed source receipt '+key)
                        c.equal(item[key],value,'source objective receipt '+key)
                    c.require(np.isfinite(item['outer_gradient_norm']),'finite source gradient')
                audit_telemetry(row['history'],probe,seed,arm,c)
                c.equal(Path(row['checkpoint']['path']),Path(cfg['checkpoints'])/f'source-{probe}-{seed}-{arm}-last200.pt','exact last200 source path')
                cp=e.load_checkpoint(row['checkpoint'],gate);state=e.policy_state(cp['state_dict'])
                c.require(all('context_to_action_head' not in name for name in cp['state_dict']),'no context state')
                c.equal(sum(cp['state_dict'][n].numel() for n in cp['parameter_names']),P,'source trainable coordinates')
                c.equal(row['policy_initialization_hash'],e.tensor_hash(state),'source template full-state digest')
                model=generators[arm]
                checkpoint_check(cp,model,dict(probe=probe,seed=seed,arm=arm),200,model,c)
                c.equal(row['initial_hash'],cp['initial_hash'],'source initial receipt');c.equal(row['frozen'],cp['initial_frozen'],'source frozen receipt')
                sources[arm]=(row['checkpoint'],state)
            for arm in e.ARMS:
                row=next(x for x in raw['targets'] if (x['probe'],x['seed'],x['arm'])==(probe,seed,arm))
                model=generators[arm].instantiate(profile['spis'][probe]).policy
                state=model.state_dict() if arm==e.ARMS[0] else sources[arm][1]
                c.equal(e.tensor_hash(model.state_dict()),e.tensor_hash(state),'identity generated model full state')
                c.equal(row['source_checkpoint'],None if arm==e.ARMS[0] else sources[arm][0],'target source reference')
                c.equal(row['initial_hash'],e.tensor_hash(state),'all target initial bytes equal source last200/fixed A')
                c.equal(row['source_policy_hash'],row['initial_hash'],'identity initialization receipt')
                c.equal(row['initializer_device'],'cpu','canonical initial state')
                plan=independent_schedule(seed,probe,caches,False)
                c.equal(row['batch_plan'],plan,'ABC target batches');c.equal(row['batch_hash'],e.json_hash(plan),'target batch digest')
                c.equal(row['updates'],500,'target actual500');c.require(len(row['losses'])==500 and np.isfinite(row['losses']).all() and min(row['losses'])>=0,'finite500 losses')
                c.require('query' not in row,'no probe query score')
                cp=e.load_checkpoint(row['checkpoint'],gate)
                checkpoint_check(cp,model,dict(probe=probe,seed=seed,arm=arm),500,model,c)
                c.equal(row['frozen'],cp['initial_frozen'],'target frozen receipt')
    expected=dict(generator_instances=18,cache_models=2,initial_tensor_sets=6,
        source_outer=2400,source_data_gradients=19200,identity_pullbacks=9600,source_inner=4800,
        target_updates=9000,target_backward=9000,source_forward=19200,target_forward=9000,query_forward=0,
        spatial_readout=56400,cache_encoder=encoder,cache_image_rows=items*20,window_cache=18,dataset_items=items,
        hdf5_opens=36,hdf5_slices=items*5,source_sha=10,public_sha=1,public_load=1,source_checkpoints=12,target_checkpoints=18,
        source_gradient_coordinates=19200*P,identity_coordinates=9600*P,source_inner_coordinates=4800*P,
        source_outer_coordinates=2400*P,target_update_coordinates=9000*P,frozen_checks=24052,
        initial_reads=0,native_steps=0,sealed_role_reads=0,
        telemetry_tasks=9600,telemetry_updates=2400,telemetry_norms=19200,telemetry_norms_B=4800,telemetry_norms_C=14400,
        telemetry_norm_coordinates=19200*P,telemetry_support_clips=4800,telemetry_outer_clips=2400)
    ledger_check(raw['ledger'],expected,cfg,c)
    return dict(status=e.AUDIT_STATUS,checks=c.count,probe_query_reads=0,original_HDF5_reads=0,
        original_initial_reads=0,model_forwards=0,gradients=0,optimizer_updates=0,native_steps=0,
        new_checkpoint_reads=30,source_checkpoint_count=12,target_checkpoint_count=18,
        identity_initializations_verified=18,actual_operations=expected,numerical_gradient_reexecution=False,
        telemetry_task_records=9600,telemetry_update_records=2400,telemetry_scalar_recomputation=True,
        later_partitions_unlocked=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    e.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','fresh CPU audit required')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg,_=e.preflight(args.binding);root=Path(cfg['output']);output=root/'train'
    e.durable_json(root/'audit-started.json',dict(pid=os.getpid(),binding=e.pin(args.binding),no_retry=True))
    process=json.loads((output/'process.json').read_text());claim=json.loads((root/'train-started.json').read_text())
    e.require(claim==dict(stage='train',binding=e.pin(args.binding),pid=process['pid'],no_automatic_retry=True),'single bound source run')
    e.require(process['pid']!=os.getpid() and process['science']==e.pin(e.science.CONFIG)
        and process['binding']==e.pin(args.binding) and process['contract']==e.pin(e.CONTRACT)
        and process['device']=='cuda:0' and process['dtype']=='float32' and process['deterministic'] is True
        and process['torch_threads']==process['interop_threads']==1
        and process['matmul_TF32'] is process['cudnn_TF32'] is False
        and process['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        and process['CPU_thread_environment']=={k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},'GPU0 training runtime')
    from experiments.run_libero_v3_outer200_v3 import real_profile
    inputs=e.declared_inputs(cfg);gate=e.PayloadGate(cfg,inputs,audit=True)
    raw=json.loads((output/'training.json').read_text())
    e.require(process['training_result']==e.pin(output/'training.json'),'primary result SHA changed before audit')
    with gate.installed(),zero_update_guard():
        item=inputs['public_weights']
        with gate.operation(item['path'],'hash'):e.require(e.pin(item['path'])=={k:item[k] for k in ['path','sha256']},'audit public provenance')
        with gate.operation(item['path'],'load'):public=torch.load(item['path'],map_location='cpu',weights_only=True)
        report=audit_training(cfg,raw,real_profile(cfg),public,gate=gate,expected_inputs=inputs)
    e.require(process['ledger']==raw['ledger'],'process ledger differs')
    progress=json.loads((output/'progress.json').read_text())
    e.require(progress['status']=='update_completed' and progress['reserved_parameter_updates']==0
        and progress['completed_update_records']==11400,'durable11400 update completion ledger')
    e.durable_json(output/'independent-audit.json',dict(**report,raw=e.pin(output/'training.json'),
        primary_process=e.pin(output/'process.json'),binding=e.pin(args.binding),pid=os.getpid(),payload_events=gate.events))
    e.durable_json(output/'completion.json',dict(status=e.COMPLETE_STATUS,
        training=e.pin(output/'training.json'),audit=e.pin(output/'independent-audit.json')))
    print(json.dumps(dict(status=report['status'],checks=report['checks'],identity_initializations=18)),flush=True)


if __name__=='__main__':main()
