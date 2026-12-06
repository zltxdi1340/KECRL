"""One terminal, post-validation-authorized comparison on disjoint tasks."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments import libero_v3_adam_reptile_validation_protocol as parent
from experiments.libero_v3_inner_horizon_freeze import pin

ROOT, require = parent.ROOT, parent.require
A, C, R, W = parent.A, parent.C, parent.R, parent.W
ARMS, TASKS, SEEDS = (A,C,R), (5,8,9), parent.SEEDS
ROWS = tuple(range(20,40))
RUN = 'libero-v3-adam-reptile-heldout-20261206-v1'
PREFIX = 'libero-v3-adam-reptile-heldout'
SCIENCE = ROOT/f'configs/{PREFIX}-science_v1.json'
DECISION = ROOT/f'configs/{PREFIX}-decision_v1.json'
VALIDATION = ROOT/'results'/parent.RUN
VAL_EVAL = ROOT/'results'/(parent.RUN+'-eval')/'eval'
VAL_AUDIT_SHA = '1c5cca4200d7cb4644e9f71dbcde71a393c3e093d6d594681e69a250aa382f44'
TRAIN_AUDIT_SHA = '4b7927bc703c078af9e6f80be322016b02f931e28479c2b5aa01ff3496b2eb92'
ADAM = parent.ADAM


def read(path):
    return json.loads(Path(path).read_text())


def decision_record():
    completion=read(VAL_EVAL/'completion.json')
    val_audit=pin(VAL_EVAL/'independent-audit.json')
    require(completion['audit']==val_audit and val_audit['sha256']==VAL_AUDIT_SHA,'audited validation lineage')
    d=completion['decision']
    require(d['passed'] is False and d['passing_candidates']==[]
            and (d['successes'][A],d['successes'][C],d['successes'][R],d['successes'][W])==(61,71,96,77)
            and d['comparisons'][R][C]['per_seed']['2026120402']==-2,'original validation decision')
    return dict(version=1,status='explicit_post_validation_terminal_exception',authorized_local_date='2026-12-06',
        validation_completion=pin(VAL_EVAL/'completion.json'),validation_independent_audit=val_audit,
        original_validation_passed=False,original_validation_gate={'R_vs_C_seed_2026120402':-2},
        candidate=R,comparators=[C,A],seeds=list(SEEDS),tasks=list(TASKS),initial_rows=list(ROWS),
        authorization='user approved one frozen held-out comparison after observing validation',
        include_all_outcomes=True,method_changes_allowed=False,seed_extension=False,
        qualification_authorized=False,retest_allowed=False,parameter_or_checkpoint_selection_allowed=False)


def source_lineage():
    train=VALIDATION/'train'
    audited=pin(train/'independent-audit.json')
    require(audited['sha256']==TRAIN_AUDIT_SHA,'original source training audit')
    report=read(audited['path'])
    raw=pin(train/'training.json')
    require(report['raw']==raw and report['warm_prefix_matches']==420
            and report['actual_operations']['source_checkpoints']==9 and report['policy_parameters']==1499144,
            'audited all-five-source lineage')
    data=read(raw['path'])
    selected=[x for x in data['sources'] if x['arm'] in (C,R)]
    require([(x['seed'],x['arm']) for x in selected]==[(s,a) for s in SEEDS for a in (C,R)],
            'all six fixed source checkpoints')
    return dict(independent_audit=audited,raw=raw,
                sources=[{k:x[k] for k in ('seed','arm','checkpoint','final_hash')} for x in selected],
                init0=data['cohorts'])


def make_science():
    cfg=read(parent.SCIENCE)
    require(read(DECISION)==decision_record(),'separately signed terminal decision required')
    fields=('policy','architecture','adaptation','data_root','versions','runtime','libero_revision',
            'public_weight_pin_declared_not_rehashed')
    out={k:cfg[k] for k in fields}
    out.update(version=1,kind='one_terminal_task5_task8_task9_blind_test',decision=pin(DECISION),parent=pin(parent.SCIENCE),
        source_lineage=source_lineage(),arms=list(ARMS),seeds=list(SEEDS),heldout_tasks=list(TASKS),
        support_indices=list(range(30)),initial_rows=list(ROWS),source_updates=0,target_steps=500,
        native_steps_max=164700,qualification_authorized=False,query_allowed=False,
        output=str(ROOT/'results'/RUN),checkpoints=str(ROOT/'checkpoints'/RUN))
    return out


def inputs(cfg,phase):
    split=read(ROOT/'configs/libero_spatial_transfer_split_candidate_v1.json')
    index=split['evaluation_initial_state_indices_by_task_role']['heldout_query_spi']
    require(split['task_roles']['heldout_query_spi']==list(TASKS)
            and tuple(index['final_evaluation'][:20])==ROWS and not set(ROWS)&set(index['qualification'])
            and split['demonstration_indices_by_task_role']['heldout_query_spi']['adaptation_support']==list(range(30)),
            'fixed final and adaptation partitions')
    if phase=='eval':
        root=ROOT/'third_party/LIBERO/libero/libero/init_files'
        return {str(x['task_id']):{**x,'path':str(root/x['path'])}
                for x in split['initial_state_files'] if x['task_id'] in TASKS}
    root=Path(cfg['data_root'])
    manifest=read(ROOT/'configs/libero_spatial_dataset_manifest_v1.json')
    return {'sources':{str(x['task_id']):dict(path=str(root/x['path']),sha256=x['sha256'],size_bytes=x['size_bytes'])
                      for x in manifest['files'] if x['task_id'] in TASKS},
            'public_weights':cfg['public_weight_pin_declared_not_rehashed']}


def target_plan(seed,task,n):
    require(seed in SEEDS and task in TASKS and type(n) is int and 1<=n<=1024,'fixed target batches')
    g=torch.Generator().manual_seed(seed+10000*task+777)
    return [{'support':torch.randint(n,(8,),generator=g).tolist()} for _ in range(500)]


def jobs():
    return [dict(probe_task=t,seed=s,arm=a,initial_state_index=i,episode_id=f'{t}-{s}-{a}-{i:02d}')
            for t in TASKS for s in SEEDS for a in ARMS for i in ROWS]


def summarize(rows):
    require(len(rows)==540 and all(all(type(r[k]) is type(v) and r[k]==v for k,v in j.items())
            and type(r['success']) is bool for r,j in zip(rows,jobs())), 'ordered complete blind matrix')
    counts={a:sum(r['success'] for r in rows if r['arm']==a) for a in ARMS}
    paired={(r['probe_task'],r['seed'],r['initial_state_index'],r['arm']):int(r['success']) for r in rows}
    comparisons={}
    for arm in (C,A):
        dif={ (t,s,i):paired[t,s,i,R]-paired[t,s,i,arm] for t in TASKS for s in SEEDS for i in ROWS}
        comparisons[arm]=dict(net=sum(dif.values()),wins=sum(v==1 for v in dif.values()),losses=sum(v==-1 for v in dif.values()),
            by_seed={str(s):sum(v for (_,ss,_),v in dif.items() if s==ss) for s in SEEDS},
            by_task={str(t):sum(v for (tt,_,_),v in dif.items() if t==tt) for t in TASKS})
    return dict(successes=counts,comparisons=comparisons,denominator_per_arm=180,
                validation_passed=False,qualification_authorized=False,retest_authorized=False)
