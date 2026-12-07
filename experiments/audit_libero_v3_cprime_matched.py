"""Independent CPU audits for the C′-Matched training and evaluation stages."""
from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from experiments import audit_libero_v3_source_abc as abc
from experiments import libero_v3_cprime_matched_protocol as p
from experiments import run_libero_v3_cprime_matched as run
from experiments.audit_libero_flip_replay import independent_summary
from experiments.libero_v3_context_free_abc_execution import load_checkpoint


def cache_counts(cfg, raw, inputs, lineage, c):
    roles = [(task,role) for task in p.SOURCES for role in ('meta_support','meta_query')]
    roles += [(task,'meta_support') for task in p.TASKS]
    c.equal([(r['task'],r['role']) for r in raw['caches']],roles,'cache scope/order')
    counts = dict(window_cache=15,source_sha=5,public_sha=1,public_load=1,hdf5_opens=30,
                  cache_encoder=0,cache_image_rows=0,dataset_items=0,hdf5_slices=0)
    windows = {}
    for record in raw['caches']:
        task,role = record['task'],record['role']
        demos = list(range(30)) if role == 'meta_support' else list(range(30,50))
        c.equal(record['source'],inputs['sources'][str(task)],'fixed cache source')
        lengths = record['demonstration_lengths']
        c.equal(set(lengths),{str(d) for d in demos},'exact demo roles')
        c.require(all(type(v) is int and v >= 2 for v in lengths.values()),'demo lengths')
        wanted = [dict(demonstration_index=d,start=i,valid_length=min(10,lengths[str(d)]-i))
                  for d in demos for i in range(1,lengths[str(d)],10)]
        c.equal(record['windows'],wanted,'causal windows')
        slices = []
        for row in wanted:
            for field in cfg['fields']:
                start = row['start'] - (field != 'actions')
                slices.append(dict(member=f"/data/demo_{row['demonstration_index']}/{field}",
                                   start=start,stop=start+row['valid_length']))
        c.equal(record['slices'],slices,'public causal reads only')
        access = record['access']
        c.equal(access['demonstration_indices'],demos,'role receipt')
        c.equal(access['task_role'],'source_spi' if task in p.SOURCES else
                'spt_validation_spi' if task in p.val.TASKS else 'heldout_query_spi','task partition')
        c.require(access['t0_excluded'] and access['simulator_state_access'] is False,'zero private values')
        n=len(wanted)
        c.require(0<n<=1024,'cache cap')
        c.equal(record['payload_bytes'],n*10*(2*512*4*4*4+(7+2+7)*4+1),'cache payload')
        if task in p.SOURCES:
            c.equal(record['cache_hash'],lineage['source_cache_hashes'][f'{task}:{role}'],'source cache SHA')
        windows[task,role] = n
        counts['dataset_items'] += n
        counts['hdf5_slices'] += len(slices)
        counts['cache_image_rows'] += 20*n
        counts['cache_encoder'] += 2*((n+7)//8)
    return counts,windows


def ledger(c,cfg,raw,expected,caps,stage):
    got=raw['ledger']
    c.equal(got['caps'],caps,'frozen operation caps')
    c.equal(got['counts'],{key:dict(attempted=value,completed=value) for key,value in expected.items()},
            'actual operations')
    c.require(all(value <= caps[key] for key,value in expected.items()),'hard operation cap')
    time_key = 'training_and_cache_wall_seconds_max' if stage == 'train' else 'closed_loop_wall_seconds_max'
    c.require(0 <= got['elapsed_seconds'] <= cfg['runtime'][time_key],'wall cap')
    c.equal(raw['denied_payloads'],[],'no denied operations')
    c.equal(raw['no_automatic_retry'],True,'no retry')


def audit_train(cfg,inputs,lineage,raw,profile,public,gate):
    c=abc.Checks()
    c.equal(raw['status'],run.TRAIN_STATUS,'complete training')
    c.equal(raw['profile'],profile['name'],'fixed policy')
    counts,windows=cache_counts(cfg,raw,inputs,lineage,c)
    reference_targets={(r['task'],r['seed']):r['batch_hash'] for r in lineage['targets']}
    endpoints={}
    want_prefix=[dict(seed=r['seed'],update=200,tensor_sha256=r['final_hash']) for r in lineage['prefixes']]
    c.equal(raw['prefixes'],want_prefix,'all three step200 tensors match')
    c.equal([(r['seed'],r['arm']) for r in raw['sources']],[(s,p.ARMS[0]) for s in p.SEEDS],'last2000 roster')
    phases=['cache']*10+['prefix200']*3+['source_fsynced']*3+['cache']*5
    c.equal([r['event'] for r in raw['events']],phases,'all prefix matches and source endpoints before target data')
    for row,ref,prefix in zip(raw['sources'],lineage['prefixes'],want_prefix):
        seed=row['seed']
        c.equal(prefix,json.loads((Path(cfg['output'])/'train'/f'prefix-{seed}.json').read_bytes()),'durable prefix')
        journal=Path(cfg['output'])/'train'/f'source-{seed}.jsonl'
        c.equal(row['journal'],p.pin(journal),'source update journal SHA')
        records=[json.loads(line) for line in journal.read_bytes().splitlines()]
        c.equal(len(records),2000,'exact2000 journal')
        rng=torch.Generator(device='cpu').manual_seed(seed+1000003)
        for i,record in enumerate(records,1):
            plan={f'{task}:{role}':torch.randint(0,windows[task,role],(8,),generator=rng).tolist()
                  for task in (0,1,3,4,7) for role in ('meta_support','meta_query')}
            found=run.base.json_hash(plan)
            c.equal(record['update'],i,'update sequence')
            c.equal(record['batch_sha256'],found,'independent source schedule')
            c.equal(record['gradient_calls'],10,'10 paired gradients')
            c.require(type(record['outer_clipped']) is bool,'clipping telemetry')
            if i <= 200:
                c.equal(found,ref['batches'][i-1],'audited C′ batch')
        model=profile['blank_policy'](seed,public)
        c.equal(run.prior.tensor_hash(model.state_dict()),ref['initial_hash'],'C′ original initialization')
        c.equal(row['checkpoint']['path'],str(p.checkpoint(cfg,(seed,p.ARMS[0]))),'source artifact path')
        cp=load_checkpoint(row['checkpoint'],gate)
        abc.checkpoint_check(cp,deepcopy(model),dict(seed=seed,arm=p.ARMS[0]),2000,model,c)
        model.load_state_dict(cp['state_dict'],strict=True)
        c.equal(row['final_hash'],cp['final_hash'],'source endpoint')
        endpoints[seed]=(row,model)
        del cp
    c.equal([(r['probe'],r['seed'],r['arm']) for r in raw['targets']],p.identities(),'last500 roster')
    for row in raw['targets']:
        task,seed,arm=(row[key] for key in ('probe','seed','arm'))
        ref,origin=endpoints[seed]
        c.equal(row['source_checkpoint'],ref['checkpoint'],'source last2000 identity')
        c.equal(row['initial_hash'],ref['final_hash'],'shared CPU source initialization')
        c.equal(row['frozen'],run.prior.frozen_hash(origin),'target frozen receipt')
        c.equal(row['updates'],500,'fixed adaptation')
        rng=torch.Generator(device='cpu').manual_seed(seed+task*10000+777)
        n=windows[task,'meta_support']
        plan=[dict(support=torch.randint(0,n,(8,),generator=rng).tolist()) for _ in range(500)]
        c.equal(row['batch_hash'],run.base.json_hash(plan),'independent target sequence')
        c.equal(row['batch_hash'],reference_targets[task,seed],'archived paired target sequence')
        c.require(len(row['losses'])==500 and all(0<=x and math.isfinite(x) for x in row['losses']),'observed losses')
        c.equal(row['checkpoint']['path'],str(p.checkpoint(cfg,(task,seed,arm))),'target artifact path')
        cp=load_checkpoint(row['checkpoint'],gate)
        abc.checkpoint_check(cp,deepcopy(origin),dict(probe=task,seed=seed,arm=arm),500,origin,c)
        del cp
    caps=p.train_caps()
    expected={**caps,**counts}
    ledger(c,cfg,raw,expected,caps,'train')
    return dict(status=p.TRAIN_AUDIT,checks=c.count,profile=profile['name'],actual_operations=expected,
                prefix_matches=want_prefix,sources=raw['sources'],targets=[{k:v for k,v in row.items() if k!='losses'}
                                                                         for row in raw['targets']])


def audit_eval(cfg,targets,lineage,raw,profile,gate):
    c=abc.Checks()
    c.equal(raw['status'],run.EVAL_STATUS,'complete evaluation')
    c.equal(raw['profile'],profile['name'],'fixed policy')
    directory=Path(cfg['output'])/'eval'
    c.equal([json.loads(line) for line in (directory/'episodes.jsonl').read_bytes().splitlines()],raw['rows'],
            'durable episode journal')
    indexed={(row['probe'],row['seed'],row['arm']):row for row in targets}
    run.replay.validate_rows(raw['rows'],p.jobs(),directory,indexed)
    c.equal({str(x) for x in directory.glob('*.npz')},{x['archive']['path'] for x in raw['rows']},'exact archive set')
    c.equal([r['task'] for r in raw['initial_access']],list(p.TASKS),'initial banks')
    for read in raw['initial_access']:
        task=read['task']
        c.equal(read['numeric_rows_decoded'],list(p.initial_indices(task)),'selection boundary')
        c.equal(read['skipped_rows_numerically_decoded'],[],'sealed row zero decode')
        c.equal(read['source_path'],cfg['initial_banks'][str(task)]['path'],'bound bank')
        c.equal(read['used_pickle_or_torch_deserialization'],False,'legacy pickle never executed')
        if task in p.held.TASKS:
            c.equal(read['checksum_reads_entire_container_bytes'],False,'no sealed qualification hash')
            c.equal(read['skipped_utf8_bytes'],0,'zero read of preceding qualification')
            c.equal(read['selected_row_sha256'],cfg['heldout_offsets'][str(task)]['selected_row_sha256'],'bound row hashes')
    actions=0
    for i,row in enumerate(raw['rows']):
        arrays=abc.read_episode(row['archive'],gate)
        n=row['terminal_step']
        actions+=n
        for key,shape in run.e.base.SHAPES.items():
            value=arrays[key]
            c.require(value.shape == (n+1,*shape) and value.dtype == (np.uint8 if key.endswith('rgb') else np.float32)
                      and np.isfinite(value).all(),'public observation schema')
        c.require(arrays['actions'].shape==(n,7) and arrays['actions'].dtype==np.float32
                  and np.isfinite(arrays['actions']).all() and np.abs(arrays['actions']).max()<=1,'valid actions')
        c.require(arrays['rewards'].shape==(n,) and arrays['rewards'].dtype==np.float64
                  and np.isfinite(arrays['rewards']).all(),'valid rewards')
        for key in ('terminated','truncated'):
            c.require(arrays[key].shape==(n,) and arrays[key].dtype==bool and not arrays[key][:-1].any(),'native done')
        c.require(type(row['success']) is bool,'typed success')
        c.equal(bool(arrays['terminated'][-1]),row['success'],'native success')
        c.equal(bool(arrays['truncated'][-1]),not row['success'],'native timeout')
        c.require(row['success'] or n==300,'timeout horizon')
        summaries=[]
        for step in range(n+1):
            summary=independent_summary({key:arrays[key][step] for key in run.e.base.SHAPES})
            summaries.append({key:summary[key] for key in ('observation_sha256','component_sha256')})
        c.equal(summaries[0],row['reset'],'native reset receipt')
        c.equal(summaries[0],lineage['reset_refs'][i],'zero-difference archived reset')
        c.equal(summaries[-1],row['terminal'],'native terminal receipt')
        c.equal(run.e.json_hash(summaries),row['observation_sequence_sha256'],'all frames')
    for target in targets:
        cp=load_checkpoint(target['checkpoint'],gate)
        run.replay.validate_checkpoint(cp,target)
        names,state=cp['parameter_names'],cp['state_dict']
        c.require(len(names)==len(set(names)) and set(names)<=set(state),'fixed trainable route')
        c.equal(sum(state[name].numel() for name in names),profile['policy_parameters'],'fixed capacity')
        c.equal(run.e.tensor_hash(state),cp['final_hash'],'checkpoint bytes')
        c.equal(run.e.tensor_hash({k:v for k,v in state.items() if k not in names}),target['frozen'],'frozen backbone')
        del cp,state
    caps=p.eval_caps()
    counts={**caps,'native_steps':actions+1500,'policy_forward':actions,'policy_actions':actions,
            'frozen_encoder':2*actions,'spatial_readout':2*actions,'observations':actions+300}
    ledger(c,cfg,raw,counts,caps,'eval')
    totals={str(t):sum(r['success'] for r in raw['rows'] if r['probe_task']==t) for t in p.TASKS}
    return dict(status=p.EVAL_AUDIT,checks=c.count,episodes=300,by_task=totals,
                successes=sum(totals.values()),actual_operations=counts,archived_resets_verified=300,
                original_validation_passed=False,qualification_authorized=False)
