"""Independent CPU audit of five-source training and paired validation origins."""
from __future__ import annotations

import json
import math
from pathlib import Path
from types import FunctionType, SimpleNamespace

import torch

from experiments import audit_libero_v3_source_abc as old
from experiments import libero_v3_adam_reptile_validation_protocol as p
from experiments import run_libero_v3_adam_reptile_validation as run
from experiments.libero_v3_context_free_abc_execution import load_checkpoint

AUDIT_STATUS='passed_independent_adam_reptile_validation_training_audit'


def check_cache(row,cfg,c):
    fn=old.cache_check
    scope=SimpleNamespace(SOURCES=(*p.SOURCES,*p.TASKS),HDF5_FIELDS=old.e.science.HDF5_FIELDS)
    independent=FunctionType(fn.__code__,{**fn.__globals__,'e':SimpleNamespace(science=scope)})
    independent(row,cfg,c)
    if row['task'] in p.TASKS:
        c.equal(row['role'],'meta_support','target-only support')
        c.equal(row['access']['task_role'],'spt_validation_spi','frozen validation role')


def plans(seed,windows):
    rng=[torch.Generator(device='cpu').manual_seed(s) for s in (seed+1000003,seed+2000003)]
    source,outer=[],[]
    for _ in range(200):
        regular,united={},{}
        for t in (0,1,3,4,7):
            m=windows[t,'meta_support']
            n=windows[t,'meta_query']
            regular[f'{t}:meta_support']=torch.randint(0,m,(8,),generator=rng[0]).tolist()
            regular[f'{t}:meta_query']=torch.randint(0,n,(8,),generator=rng[0]).tolist()
            united[str(t)]=torch.randint(0,m+n,(20,8),generator=rng[1]).tolist()
        source.append(regular)
        outer.append(united)
    targets={}
    for t in (2,6):
        g=torch.Generator(device='cpu').manual_seed(seed+10000*t+777)
        targets[t]=[{'support':torch.randint(0,windows[t,'meta_support'],(8,),generator=g).tolist()}
                    for _ in range(500)]
    return source,outer,targets


def check_telemetry(row,is_bc,c):
    if is_bc:
        c.equal(row['data_gradient_calls'],10,'five paired BC gradients')
        c.equal([x['task_id'] for x in row['telemetry']['tasks']],list(p.SOURCES),'five source contributions')
        return
    c.equal([x['task_id'] for x in row['tasks']],list(p.SOURCES),'five Adam endpoints')
    lengths=[x['net_displacement'] for x in row['tasks']]
    for x in row['tasks']:
        c.require(0<=x['net_displacement']<=x['cumulative_path_length']+1e-5
            and all(math.isfinite(x[k]) and x[k]>=0 for k in ('first_batch_loss','last_batch_loss','cumulative_path_length'))
            and type(x['clip_count']) is int and 0<=x['clip_count']<=20,'valid measured inner telemetry')
    cos=row['pairwise_cosines']
    c.equal(len(cos),10,'ten pairs')
    c.require(all(x is None or -1<=x<=1 for x in cos),'cosine range')
    valid=[x for x in cos if x is not None]
    c.equal(row['mean_pairwise_cosine'],sum(valid)/len(valid) if valid else None,'mean task cosine')
    ratio=row['mean_displacement']/(sum(lengths)/5) if any(lengths) else None
    c.equal(row['resultant_ratio'],ratio,'equal five-task resultant')
    c.require(ratio is None or 0<=ratio<=1.00001,'resultant ratio range')
    c.require(abs(row['outer_displacement']-.25*row['mean_displacement'])<5e-5,'committed pullback scale')


def audit_training(cfg,raw,profile,public,*,gate,inputs):
    c=old.Checks()
    c.equal(raw['status'],run.TRAIN_STATUS,'complete training')
    c.equal(raw['profile'],profile['name'],'profile')
    c.equal(raw['policy_parameters'],profile['policy_parameters'],'fixed capacity')
    c.equal(raw['denied_payloads'],[],'no access denials')
    c.equal(raw['automatic_retry'],False,'no retries')
    expected_caches=[(t,r) for t in p.SOURCES for r in p.ROLES]+[(t,'meta_support') for t in p.TASKS]
    c.equal([(x['task'],x['role']) for x in raw['caches']],expected_caches,'exact cache roster')
    c.equal([(x['task'],x['role']) for x in raw['payload_events'] if x['operation']=='cache_scope'],
            expected_caches,'real cache access scopes')
    windows={}
    actual=dict.fromkeys(run.caps(cfg),0)
    actual.update(public_sha=1,public_load=1,window_cache=12,source_sha=5,hdf5_opens=24)
    validation_paths={inputs['sources'][str(t)]['path'] for t in p.TASKS}
    c.require(not any(row.get('path') in validation_paths and row['operation']=='hash' for row in raw['payload_events']),
              'validation HDF5 never hashed')
    for row in raw['caches']:
        t,r=row['task'],row['role']
        c.equal(row['source'],inputs['sources'][str(t)],'bound dataset metadata')
        check_cache(row,cfg,c)
        n=len(row['windows'])
        windows[t,r]=n
        actual['dataset_items']+=n
        actual['hdf5_slices']+=len(row['slices'])
        actual['cache_encoder']+=2*((n+7)//8)
        actual['cache_image_rows']+=n*20
    c.equal(raw['cache_bytes'],sum(x['payload_bytes'] for x in raw['caches']),'cache bytes')
    sc={(x['seed'],x['arm']):x for x in raw['sources']}
    tc={(x['probe'],x['seed'],x['arm']):x for x in raw['targets']}
    c.equal(list(sc),run.identities('source'),'exact nine source endpoints')
    c.equal(list(tc),run.identities('target'),'exact 24 ordered target endpoints')
    c.equal(len(raw['sources']),9,'no duplicate source')
    c.equal(len(raw['targets']),24,'no duplicate target')
    expected_events=[dict(event='cache',task=t,role=r) for t,r in expected_caches[:-2]]
    expected_events += [dict(event='source_fsynced',seed=s,arm=a,checkpoint=sc[s,a]['checkpoint']) for s,a in sc]
    expected_events += [dict(event='cache',task=t,role='meta_support') for t in p.TASKS]
    c.equal(raw['events'],expected_events,'all nine durable endpoints precede validation HDF5 selection')
    cohorts={x['seed']:x['initial_hash'] for x in raw['cohorts']}
    c.equal(list(cohorts),list(p.SEEDS),'cohort seeds')
    matches=0
    for seed in p.SEEDS:
        cohort=profile['factory'](seed,public)
        original=cohort[p.A].template
        initial=run.tensor_hash(original.state_dict())
        c.equal(initial,cohorts[seed],'canonical CPU origin')
        frozen=run.frozen_hash(original)
        for x in cohort.values():
            c.equal(run.tensor_hash(x.template.state_dict()),initial,'identical initial arm weights')
        bc,rr,tg=plans(seed,windows)
        prefix=[]
        for arm in p.ARMS[1:]:
            x=sc[seed,arm]
            identity=dict(seed=seed,arm=arm)
            cp=checkpoint(cfg,x,'source',(seed,arm),gate,c)
            model=cohort[arm].template
            if arm==p.C:
                old.checkpoint_check(cp,model,identity,200,original,c)
            else:
                c.equal(cp['identity'],identity,'source identity')
                c.equal(cp['updates'],200,'fixed last200')
                c.equal(cp['initial_hash'],initial,'initial tensor signature')
                c.equal(cp['initial_frozen'],frozen,'frozen origin')
                c.equal(cp['optimizer'],None,'Reptile outer has no Adam')
                c.equal(cp['parameter_names'],[k for k,_ in profile['validate'](model)],'source trainable names')
                for k,v in cp['state_dict'].items():
                    like=original.state_dict()[k]
                    c.require(v.shape==like.shape and v.dtype==like.dtype and bool(torch.isfinite(v).all()),'source schema')
                    if k.endswith('fusion.0.weight'):
                        c.require(torch.equal(v[:,-3:],like[:,-3:]),'zero XYZ columns')
                model.load_state_dict(cp['state_dict'],strict=True)
            c.equal(run.frozen_hash(model),frozen,'frozen backbone unchanged')
            c.equal(cp['final_hash'],run.tensor_hash(model.state_dict()),'source tensor hash')
            c.equal(x['final_hash'],cp['final_hash'],'source receipt tensor hash')
            actual['source_checkpoints']+=1
            journal=Path(cfg['output'])/'train'/f'source-{seed}-{arm}.jsonl'
            c.equal(x['journal'],run.base.pin(journal),'durable training journal')
            records=[json.loads(line) for line in journal.read_text().splitlines()]
            c.equal(len(records),200,'fixed number of source receipts')
            for i,record in enumerate(records):
                regular=arm==p.C or (arm==p.W and i<140)
                c.equal(record['update'],i+1,'ordered updates')
                c.equal(record['phase'],'bc' if regular else 'reptile','fixed phase')
                c.equal(record['batch_sha256'],run.base.json_hash((bc if regular else rr)[i]),'independent batch schedule')
                sig=record['prefix_signature']
                if regular and i<140:
                    c.require(isinstance(sig,str) and len(sig)==64 and set(sig)<=set('0123456789abcdef'),'prefix signature')
                    if arm==p.C:
                        prefix.append(sig)
                    else:
                        c.equal(sig,prefix[i],'C and W identical policy and Adam bytes')
                        matches+=1
                else:
                    c.equal(sig,None,'prefix boundary')
                check_telemetry(record['telemetry'],regular,c)
                actual['source_outer']+=1
                actual['source_bc_outer' if regular else 'source_reptile_outer']+=1
                actual['source_backward']+=10 if regular else 100
                actual['source_forward']+=10 if regular else 100
                actual['source_inner']+=0 if regular else 100
            del cp
        for task in p.TASKS:
            for arm in p.ARMS:
                row=tc[task,seed,arm]
                origin=cohort[arm].template
                identity=dict(probe=task,seed=seed,arm=arm)
                cp=checkpoint(cfg,row,'target',(task,seed,arm),gate,c)
                c.equal(row['source_checkpoint'],sc[seed,arm]['checkpoint'] if arm!=p.A else None,'same source last200 across targets')
                c.equal(row['initial_hash'],run.tensor_hash(origin.state_dict()),'target CPU starting bytes')
                c.equal(row['frozen'],frozen,'target frozen signature')
                c.equal(row['updates'],500,'last500 only')
                c.equal(row['batch_hash'],run.base.json_hash(tg[task]),'independent common target batch schedule')
                c.require(len(row['losses'])==500 and all(math.isfinite(x) and x>=0 for x in row['losses']),'target losses')
                from copy import deepcopy
                old.checkpoint_check(cp,deepcopy(origin),identity,500,origin,c)
                actual['target_checkpoints']+=1
                for key in ('target_updates','target_forward','target_backward'):
                    actual[key]+=500
                del cp
    actual['spatial_readout']=2*(actual['target_forward']+actual['source_forward'])
    c.equal(matches,420,'all warm prefixes')
    c.equal(raw['ledger']['caps'],run.caps(cfg),'bound hard caps')
    c.equal(raw['ledger']['counts'],{k:dict(attempted=v,completed=v) for k,v in actual.items()},'observed operation ledger')
    c.require(0<=raw['ledger']['elapsed_seconds']<=7200,'training wall cap')
    return dict(status=AUDIT_STATUS,checks=c.count,profile=profile['name'],actual_operations=actual,
                warm_prefix_matches=matches,targets=raw['targets'],policy_parameters=profile['policy_parameters'])


def checkpoint(cfg,row,kind,ident,gate,c):
    c.equal(row['checkpoint']['path'],str(run.checkpoint_path(cfg,kind,ident).resolve()),'fixed artifact path')
    return load_checkpoint(row['checkpoint'],gate)


def load_public(item,gate,ledger=None):
    expected={k:item[k] for k in ('path','sha256')}
    with gate.operation(item['path'],'hash'):
        actual=run.base.pin(item['path']) if ledger is None else ledger.call('public_sha',run.base.pin,item['path'])
        p.require(actual==expected and Path(item['path']).stat().st_size==item['size_bytes'],'public weights hash/size')
    with gate.operation(item['path'],'load'):
        if ledger is None:
            return torch.load(item['path'],map_location='cpu',weights_only=True)
        return ledger.call('public_load',torch.load,item['path'],map_location='cpu',weights_only=True)
