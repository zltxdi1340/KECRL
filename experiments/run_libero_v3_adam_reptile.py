"""Bound GPU0 training, with durable outer updates and final checkpoints."""
from __future__ import annotations

import argparse
from copy import deepcopy
import os
from pathlib import Path

import torch

from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_protocol as p
from experiments import run_libero_v3_inner_horizon as previous
from experiments.run_libero_v3_source_abc import FeatureCache, batch, checkpoint_value
from src.algorithms import libero_bc_adam_reptile_v1 as learning
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
from src.algorithms.libero_bc_fomaml_inner_horizon_v1 import InnerHorizonLearner, B5


def real_profile(cfg):
    profile = previous.real_profile({**cfg, 'seeds': previous.e.SEEDS})
    # Legacy profiles validate seed identity. Keep its fixed historical
    # configuration and construct this experiment's cohort explicitly.
    import json
    from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
    from src.skills.libero_pick_place_spt_context_free_v3 import build_context_free_spt, make_context_free_abc

    family = json.loads((p.ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    settings = json.loads((p.ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record = build_context_free_spt(family, settings)

    def blank(seed, public):
        p.require(seed in p.SEEDS, 'unbound seed')
        return make_visual_readout_policy_v3(cfg['policy'], arm='spatial_coordinates_zero_xyz',
                                             seed=seed, public_state=public)

    def factory(seed, public):
        p.require(seed in p.SEEDS, 'unbound seed')
        original = make_context_free_abc(record, cfg['policy'], seed=seed, public_state=public)
        return {p.A: original[p.A], p.C: original[p.C],
                p.R: original[p.C].clone_candidate(), p.W: original[p.C].clone_candidate()}

    return {**profile, 'name': e.PROFILE, 'factory': factory, 'blank_policy': blank}


def prefix_signature(candidate, optimizer):
    """Hash trainable weights and complete Adam state after each shared update."""
    from experiments.libero_v3_adam_reptile_freeze import canonical
    import hashlib

    tensors = dict(candidate.generator_route())
    state = optimizer.state_dict()
    for index, slots in state['state'].items():
        for name, value in slots.items():
            p.require(torch.is_tensor(value), 'unexpected Adam state value')
            tensors[f'adam.{index}.{name}'] = value
    digest = hashlib.sha256(canonical(state['param_groups']).encode())
    digest.update(e.previous.tensor_hash(tensors).encode())
    return digest.hexdigest()


def train_core(cfg, inputs, profile, public, *, gate, ledger, device, cache_factory=FeatureCache):
    output = Path(cfg['output']) / 'train'
    output.mkdir(parents=True, exist_ok=False)
    checkpoints = Path(cfg['checkpoints'])
    checkpoints.mkdir(parents=True, exist_ok=False)
    e.previous.fsync_directory(output.parent)
    e.previous.fsync_directory(checkpoints.parent)
    state = dict(status=e.TRAIN_STATUS, profile=profile['name'], events=[], sources=[], targets=[],
                 cohorts=[], folds=[], policy_parameters=profile['policy_parameters'], automatic_retry=False)
    ident = lambda probe, seed, arm: dict(probe=probe, seed=seed, arm=arm)
    try:
        with e.observed_training(ledger) as mode:
            for fold in cfg['folds']:
                probe, tasks = fold['probe_task'], fold['source_update_tasks']
                access = e.FoldAccess(probe, state['events'])
                encoder = profile['blank_policy'](p.SEEDS[0], public).to(device)
                frozen = e.previous.frozen_hash(encoder)
                loader = cache_factory(cfg, inputs, encoder.visual_encoder, gate, ledger)
                caches = {}

                def cache(task, role):
                    with gate.cache_scope(access, task, role):
                        arrays, _ = loader.build(task, role)
                    caches[(task, role)] = {k: v.to(device) for k, v in arrays.items()}

                for task in tasks:
                    for role in ('meta_support', 'meta_query'):
                        cache(task, role)
                p.require(e.previous.frozen_hash(encoder) == frozen, 'cache encoder changed')
                del encoder
                unions = {t: {name: torch.cat((value, caches[t, 'meta_query'][name]))
                              for name, value in caches[t, 'meta_support'].items()} for t in tasks}
                sizes = {f'{t}:{role}': len(data['actions']) for (t, role), data in caches.items()}
                cohorts, source_rows = {}, {}
                mode['phase'] = 'source'
                for seed in p.SEEDS:
                    cohort = profile['factory'](seed, public)
                    cohorts[seed] = cohort
                    check_initial(cohort, profile, frozen)
                    common_hash = e.previous.tensor_hash(cohort[p.A].template.state_dict())
                    state['cohorts'].append(dict(probe=probe, seed=seed, initial_hash=common_hash))
                    bc_plan = p.schedule(seed, probe, sizes, source=True)
                    reptile_plan = p.schedule(seed, probe, sizes, source=True, reptile=True)
                    prefix = []
                    for arm in p.ARMS[1:]:
                        candidate = cohort[arm].to(device)
                        learner = InnerHorizonLearner(candidate, arm=p.C, probe_task=probe) if arm in (p.C, p.W) else None
                        journal = output / f'source-{probe}-{seed}-{arm}.jsonl'
                        for step in range(p.OUTER):
                            signature = None
                            if p.is_bc(arm, step):
                                ids = bc_plan[step]
                                values = [LiberoBCMetaTask(profile['spis'][task],
                                    batch(caches[task, 'meta_support'], ids[f'{task}:meta_support'], device),
                                    batch(caches[task, 'meta_query'], ids[f'{task}:meta_query'], device))
                                    for task in tasks]
                                receipt = ledger.call('source_outer', ledger.call, 'source_bc_outer',
                                                      learner.step, values, p.C)
                                if step < p.PREFIX:
                                    signature = prefix_signature(candidate, learner.optimizer)
                                    if arm == p.C:
                                        prefix.append(signature)
                                    else:
                                        p.require(signature == prefix[step], 'warm BC prefix bytes differ')
                            else:
                                ids = reptile_plan[step]
                                def minibatch(spi, index):
                                    task = spi.parameter_binding['task_id']
                                    return batch(unions[task], ids[str(task)][index], device)

                                receipt = learning.reptile_step(
                                    candidate, [profile['spis'][t] for t in tasks], minibatch,
                                    learn=lambda fn: fn(),
                                    inner_step=lambda fn: ledger.call('source_inner', fn),
                                    update=lambda fn: ledger.call('source_outer', ledger.call, 'source_reptile_outer', fn))
                            e.previous.append_journal(journal, dict(update=step+1, phase='bc' if p.is_bc(arm, step) else 'reptile',
                                prefix_signature=signature, batch_sha256=e.previous.json_hash(ids), telemetry=receipt))
                        candidate.to('cpu')
                        p.require(e.previous.frozen_hash(candidate.template) == frozen, 'source backbone changed')
                        identity = ident(probe, seed, arm)
                        cp = dict(identity=identity, updates=200, state_dict=candidate.template.state_dict(),
                                  initial_hash=common_hash, initial_frozen=frozen,
                                  final_hash=e.previous.tensor_hash(candidate.template.state_dict()),
                                  parameter_names=[n for n, _ in profile['validate'](candidate.template)],
                                  optimizer=e.previous.cpu_copy(learner.optimizer.state_dict()) if arm == p.C else None)
                        row = dict(**identity, checkpoint=e.previous.save_checkpoint(
                            e.checkpoint_path(cfg, 'source', (probe, seed, arm)), cp, gate, ledger, 'source_checkpoints'),
                            journal=e.pin(journal), final_hash=cp['final_hash'])
                        source_rows[seed, arm] = row
                        state['sources'].append(row)
                        access.complete('source', seed, arm)
                        del candidate, learner, cp
                del unions, caches
                caches = {}
                cache(probe, 'meta_support')
                data = caches[probe, 'meta_support']
                mode['phase'] = 'target'
                for seed, cohort in cohorts.items():
                    plan = p.schedule(seed, probe, {'support': len(data['actions'])}, source=False)
                    for arm, generator in cohort.items():
                        policy = generator.instantiate(profile['spis'][probe]).policy
                        before = e.previous.tensor_hash(policy.state_dict())
                        source = source_rows.get((seed, arm))
                        expected = source['final_hash'] if source else e.previous.tensor_hash(generator.template.state_dict())
                        p.require(before == expected and e.previous.frozen_hash(policy) == frozen, 'CPU target origin differs')
                        policy.to(device).train()
                        route = profile['validate'](policy)
                        optimizer = torch.optim.Adam([v for _, v in route], **learning.ADAM)
                        losses = [ledger.call('target_updates', learning.adam_step, policy, route, optimizer,
                                  batch(data, indices['support'], device), learn=lambda fn: fn()) for indices in plan]
                        identity = ident(probe, seed, arm)
                        p.require(e.previous.frozen_hash(policy) == frozen
                                  and e.previous.tensor_hash(generator.template.state_dict()) == before, 'target changed origin or backbone')
                        cp = checkpoint_value(policy, optimizer, identity=identity, updates=500,
                                              names=[n for n, _ in route], initial_hash=before, initial_frozen=frozen)
                        row = dict(**identity, checkpoint=e.previous.save_checkpoint(
                            e.checkpoint_path(cfg, 'target', (probe, seed, arm)), cp, gate, ledger, 'target_checkpoints'),
                            initial_hash=before, frozen=frozen, updates=500, losses=losses,
                            source_checkpoint=source['checkpoint'] if source else None,
                            batch_hash=e.previous.json_hash(plan))
                        state['targets'].append(row)
                        access.complete('target', seed, arm)
                        del policy, route, optimizer, cp
                state['folds'].append(dict(probe=probe, caches=loader.records, peak_cache_bytes=loader.bytes))
                del data, caches, loader, cohorts
        state.update(ledger=ledger.snapshot(), payload_events=gate.events, denied_payloads=gate.denials)
        e.previous.durable_json(output/'training.json', state)
        return state
    except BaseException as error:
        e.previous.durable_json(output/'stopped.json', dict(error=repr(error), ledger=ledger.snapshot(),
                                events=state['events'], payload_events=gate.events, automatic_retry=False))
        raise


def check_initial(cohort, profile, frozen):
    hashes, storages, schemas = [], set(), []
    p.require(tuple(cohort) == p.ARMS, 'cohort arm order differs')
    for generator in cohort.values():
        route = profile['validate'](generator.template)
        p.require(sum(v.numel() for _, v in route) == profile['policy_parameters'], 'trainable capacity differs')
        schema = [(n, tuple(v.shape), v.dtype) for n, v in route]
        owned = {v.untyped_storage().data_ptr() for _, v in route}
        p.require(not storages.intersection(owned), 'shared trainable storage across arms')
        storages.update(owned)
        schemas.append(schema)
        hashes.append(e.previous.tensor_hash(generator.template.state_dict()))
        p.require(e.previous.frozen_hash(generator.template) == frozen, 'cohort frozen state differs')
    p.require(len(set(hashes)) == 1 and schemas.count(schemas[0]) == 4, 'same initial tensors required')


def main():
    from experiments import libero_v3_adam_reptile_freeze as freeze

    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    cfg, bound = freeze.validate(args.binding, 'train')
    e.check_deadline()
    device, gpu = e.previous.runtime(cfg)
    e.previous.claim(cfg, e.pin(args.binding))
    inputs = bound['inputs']
    gate, ledger = e.PayloadGate(cfg, inputs), e.ledger(cfg)
    with gate.installed():
        item = inputs['public_weights']
        e.previous.checked_pin(gate, ledger, 'public_sha', item)
        with gate.operation(item['path'], 'load'):
            public = ledger.call('public_load', torch.load, item['path'], map_location='cpu', weights_only=True)
        train_core(cfg, inputs, real_profile(cfg), public, gate=gate, ledger=ledger, device=device)
    directory = Path(cfg['output'])/'train'
    e.previous.durable_json(directory/'process.json', dict(
        pid=os.getpid(), GPU=gpu, binding=e.pin(args.binding), training=e.pin(directory/'training.json')))


if __name__ == '__main__':
    main()
