"""Versioned post-hoc control with the audited C′ computation and a longer run."""
from __future__ import annotations

from pathlib import Path

import torch

from experiments import analyze_libero_v3_final_statistics as stats
from experiments import libero_v3_adam_reptile_heldout_protocol as held
from experiments import libero_v3_adam_reptile_validation_protocol as val

ROOT, require, pin = val.ROOT, val.require, val.pin
SEEDS, SOURCES = val.SEEDS, val.SOURCES
TASKS = tuple(sorted(val.TASKS + held.TASKS))
ARMS = (stats.M,)
PREFIX, OUTER = 200, 2000
NAME = 'libero-v3-cprime-matched'
RUN = NAME + '-20261206-v1'
SCIENCE = ROOT / 'configs' / f'{NAME}-science_v1.json'
FREEZE = ROOT / 'configs' / f'{NAME}-freeze_v1.json'
WHITELIST = ROOT / 'configs' / f'{NAME}-whitelist_v1.json'
LOG = ROOT / 'logs' / RUN
OUTPUT = ROOT / 'results' / RUN
BINDINGS = {stage: ROOT / 'configs' / f'{NAME}-{stage}-binding_v1.json' for stage in ('train','eval')}
READOUT = 'fixed_v3_cprime_matched'
TRAIN_AUDIT = 'passed_independent_cprime_matched_train'
EVAL_AUDIT = 'passed_independent_cprime_matched_eval'
COMPLETE = 'complete_independently_audited_cprime_matched_300'


def initial_indices(task):
    require(task in TASKS and type(task) is int, 'fixed target task')
    return tuple(range(20)) if task in val.TASKS else held.ROWS


def jobs():
    return [dict(probe_task=t, seed=s, arm=stats.M, initial_state_index=i,
                 episode_id=f'{t}-{s}-{stats.M}-{i:02d}')
            for t in TASKS for s in SEEDS for i in initial_indices(t)]


def identities():
    return [(t,s,stats.M) for t in TASKS for s in SEEDS]


def checkpoint(cfg, ident):
    kind = 'target' if len(ident) == 3 else 'source'
    updates = 500 if kind == 'target' else OUTER
    return Path(cfg['checkpoints']) / ('-'.join([kind,*map(str,ident),f'last{updates}'])+'.pt')


def source_schedule(seed, sizes):
    keys = [f'{t}:{r}' for t in SOURCES for r in val.ROLES]
    require(seed in SEEDS and set(sizes) == set(keys) and all(0 < n <= 1024 for n in sizes.values()),
            'fixed source windows')
    rng = torch.Generator().manual_seed(seed+1000003)
    return [{key:torch.randint(sizes[key], (8,), generator=rng).tolist() for key in keys} for _ in range(OUTER)]


def target_schedule(seed, n, task):
    return val.schedule(seed,{'support':n},task=task) if task in val.TASKS else held.target_plan(seed,task,n)


def train_caps():
    return dict(source_outer=6000, source_bc_outer=6000, source_forward=60000, source_backward=60000,
        target_updates=7500, target_forward=7500, target_backward=7500, spatial_readout=135000,
        source_checkpoints=3, target_checkpoints=15, window_cache=15, source_sha=5,
        cache_encoder=15*2*128, cache_image_rows=15*1024*20, dataset_items=15*1024,
        hdf5_slices=15*1024*5, hdf5_opens=30, public_sha=1, public_load=1,
        initial_reads=0, native_steps=0, sealed_role_reads=0)


def eval_caps():
    return dict(models=15, checkpoint_sha=15, checkpoint_load=15, weight_checks=30, frozen_checks=30,
        adapters=15, resets=300, episodes=300, archive_writes=300, stabilization_steps=1500, native_steps=91500,
        policy_forward=90000, policy_actions=90000, frozen_encoder=180000, spatial_readout=180000,
        observations=90300, initial_reads=5, numeric_rows=100, hdf5_reads=0, backwards=0,
        optimizer_updates=0, sealed_role_reads=0, extra_render_calls=0)


def science():
    base=held.read(val.SCIENCE)
    return {**{k:base[k] for k in ('static_template','policy','architecture','adaptation','data_root','versions',
                'libero_revision','public_weight_pin_declared_not_rehashed','fields','closed_loop')},
        'kind':'post_hoc_cprime_matched_outer2000', 'parent':pin(val.SCIENCE),
        'archive':dict(path=str(stats.INDEX),sha256=stats.INDEX_SHA), 'seeds':list(SEEDS),
        'source_tasks':list(SOURCES), 'target_tasks':list(TASKS),
        'source_outer_steps':OUTER, 'source_rng_offset':1000003, 'source_adam':base['source_adam'],
        'target_updates_per_model':500, 'target_batch_size':8,
        'train_caps':train_caps(), 'eval_caps':eval_caps(),
        'original_validation_passed':False, 'qualification_authorized':False,
        'no_automatic_retry':True, 'output':str(OUTPUT), 'checkpoints':str(ROOT/'checkpoints'/RUN),
        'runtime':{**base['runtime'],'training_and_cache_wall_seconds_max':3600,
                   'closed_loop_wall_seconds_max':3600}}


def inputs(cfg, stage):
    if stage == 'eval':
        return {**val.declared_inputs(cfg,phase='eval'),**held.inputs(cfg,'eval')}
    prior = val.declared_inputs(cfg,phase='train')
    return {**prior,'sources':{**prior['sources'],**held.inputs(cfg,'train')['sources']}}


def training_lineage():
    """Use the audited tensor signatures and schedules, without opening old tensors."""
    reader = stats.Metadata()
    index = reader.load(dict(path=str(stats.INDEX),sha256=stats.INDEX_SHA))
    audits = {stage:reader.load(index['stages'][stage]['artifact_pins']['training_independent_audit'])
              for stage in ('validation','held_out')}
    raw = {stage:reader.load(audit['raw']) for stage,audit in audits.items()}
    cprime = {row['seed']:row for row in raw['validation']['sources'] if row['arm'] == stats.C}
    require(list(cprime) == list(SEEDS), 'prior C′ endpoints')
    prefixes = []
    for seed,row in cprime.items():
        journal = reader.load(row['journal'],lines=True)
        require(len(journal) == PREFIX and all(r['update']==i and r['phase']=='bc'
                 and r['telemetry']['data_gradient_calls']==10 for i,r in enumerate(journal,1)),
                'audited C′ prefix journal')
        prefixes.append(dict(seed=seed, final_hash=row['final_hash'],
            batches=[r['batch_sha256'] for r in journal], initial_hash=next(
                r['initial_hash'] for r in raw['validation']['cohorts'] if r['seed']==seed)))
    require(audits['validation']['actual_operations']['source_forward']==88200, 'validation compute provenance')
    targets = [dict(task=t, seed=s, batch_hash=next(
        row['batch_hash'] for row in raw['validation' if t in val.TASKS else 'held_out']['targets']
        if (row['probe'],row['seed'],row['arm']) == (t,s,stats.C))) for t,s,_ in identities()]
    return dict(prefixes=prefixes, targets=targets, metadata=reader.inputs,
                source_cache_hashes={f"{r['task']}:{r['role']}":r['cache_hash']
                                     for r in raw['validation']['caches'] if r['task'] in SOURCES})


def evaluation_lineage():
    reader = stats.Metadata()
    cells = stats.standard_cells(reader)
    refs = [cells['validation' if j['probe_task'] in val.TASKS else 'held_out'][stats.pair_key(j)][stats.C]['reset']
            for j in jobs()]
    return dict(reset_refs=refs, metadata=reader.inputs)
