"""Frozen five-source, two-validation-task Adam-Reptile definition."""
from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments import libero_v3_adam_reptile_protocol as source
from experiments.libero_v3_inner_horizon_freeze import pin
from src.algorithms.libero_bc_adam_reptile_v1 import A, C, R, W, ARMS, ADAM, BETA, K

ROOT, require = source.ROOT, source.require
SOURCES, TASKS = (0, 1, 3, 4, 7), (2, 6)
SEEDS = (2026120401, 2026120402, 2026120403)
RUN = 'libero-v3-adam-reptile-validation-20261205-v1'
SCIENCE = ROOT/'configs/libero-v3-adam-reptile-validation-science_v1.json'
OUTER, PREFIX, POLICY_PARAMETERS = 200, 140, 1499144
ROLES = ('meta_support', 'meta_query')
SOURCE_RESULT = ROOT/'results/libero-v3-adam-reptile-20261203-v1-eval/eval/completion.json'
SOURCE_AUDIT_SHA = '2dba5dc42c16096034f4472896401bdaffc3c0f35088c4aaa41815084c8efc65'


def budget():
    bc = {A: 0, C: 600, R: 0, W: 420}
    rp = {A: 0, C: 0, R: 600, W: 180}
    gradients = {a: 10*bc[a]+100*rp[a] for a in ARMS}
    return dict(source_outer=1800, source_bc_outer=sum(bc.values()), source_reptile_outer=sum(rp.values()),
                source_inner=sum(rp.values())*100, source_backward=sum(gradients.values()),
                source_forward=sum(gradients.values()), source_gradients_by_arm=gradients,
                target_updates=12000, target_forward=12000, target_backward=12000,
                spatial_readout=2*(sum(gradients.values())+12000), source_checkpoints=9,
                target_checkpoints=24, warm_prefix_matches=420, episodes=480,
                native_steps_max=146400, validation_query_reads=0, heldout_reads=0,
                qualification_reads=0, heldout_hashes=0)


def make_science():
    prev = json.loads(source.SCIENCE.read_text())
    result = json.loads(SOURCE_RESULT.read_text())
    audit = result['audit']
    require(audit['sha256']==SOURCE_AUDIT_SHA and pin(audit['path'])==audit
            and result['decision']['passing_candidates']==[R,W], 'independently audited source gate required')
    audited = json.loads(Path(audit['path']).read_text())
    require(audited['decision']==result['decision'] and audited['episodes']==480, 'source decision lineage')
    fields = ('static_template','policy','architecture','context','adaptation','fields','data_root',
              'versions','libero_revision','public_weight_pin_declared_not_rehashed','closed_loop','support_demonstrations')
    cfg = {x: prev[x] for x in fields}
    cfg.update(kind='adam_reptile_validation_task2_task6', status='frozen_definition_requires_execution_binding',
               version=1, source_gate=pin(SOURCE_RESULT), parent=pin(source.SCIENCE), source_audit=audit,
               source_tasks=list(SOURCES), validation_tasks=list(TASKS), heldout_tasks=[5,8,9],
               arms=list(ARMS), seeds=list(SEEDS), primary_candidate=R, parallel_warm_candidate=W,
               source_adam=ADAM, inner_steps=K, pull_beta=BETA, outer_updates=OUTER, warm_prefix=PREFIX,
               batch_size=8, source_rng_offsets=[1000003,2000003], target_rng='seed + task*10000 + 777',
               source_query_indices=list(range(30,50)), validation_support_indices=list(range(30)),
               validation_support_manifest_role='adaptation_support', validation_query_allowed=False,
               validation_container_whole_sha_allowed=False, validation_initial_rows=list(range(20)),
               heldout_allowed=False, qualification_allowed=False, target_steps=500, target_checkpoint='last500',
               source_barrier='all nine source last200 fsync and SHA receipts before any validation support load',
               continuation=dict(net_min=6, per_seed_min=0, strict_seed_wins_min=2, per_task_min=-3,
                                 comparisons=[A,C], candidates=[R,W], heldout_auto_unlock=False),
               budgets=budget(), runtime={**prev['runtime'],
                   'CUDA_VISIBLE_DEVICES':prev['runtime']['GPU_UUID'],'MUJOCO_EGL_DEVICE_ID':'1'},
               output=str(ROOT/'results'/RUN), checkpoints=str(ROOT/'checkpoints'/RUN))
    return json.loads(json.dumps(cfg, allow_nan=False))


def declared_inputs(cfg, *, phase):
    split = json.loads((ROOT/'configs/libero_spatial_transfer_split_candidate_v1.json').read_text())
    require(split['task_roles']['source_spi']==list(SOURCES)
            and split['task_roles']['spt_validation_spi']==list(TASKS)
            and split['demonstration_indices_by_task_role']['spt_validation_spi']['adaptation_support']==list(range(30)),
            'validation split drift')
    if phase=='eval':
        root=ROOT/'third_party/LIBERO/libero/libero/init_files'
        records={str(x['task_id']):{**x,'path':str(root/x['path'])}
                 for x in split['initial_state_files'] if x['task_id'] in TASKS}
        require(set(records)=={'2','6'},'only two validation initial declarations')
        return records
    manifest=json.loads((ROOT/'configs/libero_spatial_dataset_manifest_v1.json').read_text())
    root=Path(cfg['data_root'])
    sources={str(x['task_id']): dict(path=str(root/x['path']),sha256=x['sha256'],size_bytes=x['size_bytes'])
             for x in manifest['files'] if x['task_id'] in (*SOURCES,*TASKS)}
    require(set(sources)=={str(t) for t in (*SOURCES,*TASKS)},'exact experiment dataset declarations')
    return dict(sources=sources, public_weights=cfg['public_weight_pin_declared_not_rehashed'])


def schedule(seed, sizes, *, task=None, reptile=False):
    require(seed in SEEDS and type(seed) is int and (task is None or task in TASKS), 'schedule identity')
    growth = task is None
    keys = [f'{t}:{r}' for t in SOURCES for r in ROLES] if growth else ['support']
    require(set(sizes)==set(keys) and all(type(x) is int and 1<=x<=1024 for x in sizes.values()), 'schedule window bounds')
    if reptile:
        require(growth,'source-only inner sampling')
        rng = torch.Generator().manual_seed(seed+2000003)
        return [{str(t):torch.randint(sum(sizes[f'{t}:{r}'] for r in ROLES),(K,8),generator=rng).tolist()
                 for t in SOURCES} for _ in range(OUTER)]
    rng = torch.Generator().manual_seed(seed+(1000003 if growth else task*10000+777))
    return [{k:torch.randint(sizes[k],(8,),generator=rng).tolist() for k in keys} for _ in range(OUTER if growth else 500)]


def jobs():
    return [dict(probe_task=t, seed=s, arm=a, initial_state_index=i, episode_id=f'{t}-{s}-{a}-{i:02d}')
            for t in TASKS for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    fields = (*jobs()[0], 'success')
    require(len(rows)==480 and all(all(type(row[k]) is type(v) and row[k]==v for k,v in job.items())
            and type(row['success']) is bool for row,job in zip(rows,jobs())), 'complete ordered validation outcomes')
    rows = [{k: row[k] for k in fields} for row in rows]
    counts = {a: sum(r['success'] for r in rows if r['arm']==a) for a in ARMS}
    cells = {(r['probe_task'],r['seed'],r['initial_state_index'],r['arm']):int(r['success']) for r in rows}
    comparisons = {}
    for a in (R,W):
        comparisons[a] = {}
        for b in (A,C):
            dif = {(t,s,i):cells[t,s,i,a]-cells[t,s,i,b] for t in TASKS for s in SEEDS for i in range(20)}
            seeds = {str(s):sum(v for (_,ss,_),v in dif.items() if s==ss) for s in SEEDS}
            tasks = {str(t):sum(v for (tt,_,_),v in dif.items() if t==tt) for t in TASKS}
            net = counts[a]-counts[b]
            comparisons[a][b] = dict(net=net, per_seed=seeds, per_task=tasks,
                wins=sum(v==1 for v in dif.values()), losses=sum(v==-1 for v in dif.values()),
                passed=net>=6 and min(seeds.values())>=0 and sum(v>0 for v in seeds.values())>=2 and min(tasks.values())>=-3)
    passing = [a for a in (R,W) if all(v['passed'] for v in comparisons[a].values())]
    return dict(passed=bool(passing), passing_candidates=passing, successes=counts, comparisons=comparisons,
                primary_passed=R in passing, denominator_per_arm=120, heldout_authorized=False,
                qualification_authorized=False)
