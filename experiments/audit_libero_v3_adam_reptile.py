"""Fresh CPU audit of Adam-Reptile lineage, data and operation receipts."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch

from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_protocol as p
from experiments.audit_libero_v3_source_abc import Checks, cache_check, checkpoint_check
from experiments.libero_action_component_audit_execution import zero_update_guard
from experiments.run_libero_v3_adam_reptile import real_profile


def plans(probe, seed, lookup, tasks):
    """Reconstruct each stream without calling the runner's scheduler."""
    bc = torch.Generator(device='cpu').manual_seed(1000003 + 100000 * probe + seed)
    rr = torch.Generator(device='cpu').manual_seed(2000003 + 100000 * probe + seed)
    tg = torch.Generator(device='cpu').manual_seed(777 + 10000 * probe + seed)
    windows = {key: len(row['windows']) for key, row in lookup.items()}
    sources, unions = [], []
    for _ in range(200):
        per_role, per_union = {}, {}
        for task in tasks:
            n, m = (windows[task, role] for role in ('meta_support', 'meta_query'))
            per_role[f'{task}:meta_support'] = torch.randint(0, n, (8,), generator=bc).tolist()
            per_role[f'{task}:meta_query'] = torch.randint(0, m, (8,), generator=bc).tolist()
            per_union[str(task)] = torch.randint(0, n+m, (20, 8), generator=rr).tolist()
        sources.append(per_role)
        unions.append(per_union)
    return sources, unions, [{'support': torch.randint(0, windows[probe, 'meta_support'], (8,),
                                                        generator=tg).tolist()} for _ in range(500)]


def read_jsonl(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def audit_telemetry(stats, phase, tasks, c):
    if phase == 'bc':
        c.equal(stats['data_gradient_calls'], 8, 'BC source gradients')
        c.equal(stats['disposable_policy_sgd_updates'], 0, 'no BC temporary optimizer')
        c.equal(stats['generator_vjp_calls'], 0, 'no generator VJP')
        c.equal([row['task_id'] for row in stats['telemetry']['tasks']], tasks, 'BC task roster')
        return
    c.equal([row['task_id'] for row in stats['tasks']], tasks, 'Reptile task roster')
    for row in stats['tasks']:
        n, path = row['net_displacement'], row['cumulative_path_length']
        c.require(0 <= n <= path + 1e-5 and math.isfinite(path), 'endpoint displacement/path triangle inequality')
        c.require(all(math.isfinite(row[k]) and row[k] >= 0 for k in ('first_batch_loss', 'last_batch_loss')),
                  'existing minibatch loss')
        c.require(type(row['clip_count']) is int and 0 <= row['clip_count'] <= 20, 'clipping count')
    avg_length = sum(x['net_displacement'] for x in stats['tasks']) / 4
    expected = stats['mean_displacement'] / avg_length if avg_length else None
    c.equal(stats['resultant_ratio'], expected, 'resultant ratio derivation')
    c.require(expected is None or 0 <= expected <= 1.00001, 'resultant ratio range')
    c.require(abs(stats['outer_displacement'] - .25 * stats['mean_displacement']) < 5e-5,
              'actual committed update matches .25 pull within FP32 rounding')
    cosines = stats['pairwise_cosines']
    c.equal(len(cosines), 6, 'six pair angles')
    c.require(all(x is None or -1 <= x <= 1 for x in cosines), 'cosine range')
    valid = [x for x in cosines if x is not None]
    c.equal(stats['mean_pairwise_cosine'], sum(valid) / len(valid) if valid else None, 'pairwise aggregate')


def audit_training(cfg, raw, profile, public, *, gate, expected_inputs):
    c = Checks()
    c.equal(raw['status'], e.TRAIN_STATUS, 'completed training required')
    c.equal(raw['profile'], profile['name'], 'profile separation')
    c.equal(raw['policy_parameters'], profile['policy_parameters'], 'fixed capacity')
    c.equal(raw['denied_payloads'], [], 'no denied payload attempts')
    c.equal(raw['automatic_retry'], False, 'no retry')
    c.equal([row['probe'] for row in raw['folds']], list(p.PROBES), 'fold order')
    for kind in ('source', 'target'):
        c.equal([tuple(x[k] for k in ('probe', 'seed', 'arm')) for x in raw[kind+'s']],
                e.identities(kind), 'endpoint coverage/order')
    cohorts = {(row['probe'], row['seed']): row['initial_hash'] for row in raw['cohorts']}
    c.equal(list(cohorts), [(probe, seed) for probe in p.PROBES for seed in p.SEEDS], 'CPU initial cohort order')
    source, target = ({tuple(row[k] for k in ('probe', 'seed', 'arm')): row
                       for row in raw[kind+'s']} for kind in ('source', 'target'))
    events, casts = [], []
    actual = dict.fromkeys(e.caps(cfg), 0)
    actual.update(public_sha=1, public_load=1)
    prefix_checks = 0
    for fold in raw['folds']:
        probe = fold['probe']
        tasks = [t for t in p.SOURCES if t != probe]
        roles = [(t, role) for t in tasks for role in ('meta_support', 'meta_query')]
        lookup = {(row['task'], row['role']): row for row in fold['caches']}
        c.equal(list(lookup), roles + [(probe, 'meta_support')], 'only admitted ordered fold caches')
        c.equal(len(fold['caches']), 9, 'nine cache records per fold')
        c.equal(fold['peak_cache_bytes'], sum(row['payload_bytes'] for row in fold['caches']), 'fold cache bytes')
        for row in fold['caches']:
            c.equal(row['source'], expected_inputs['sources'][str(row['task'])], 'source declaration')
            cache_check(row, cfg, c)
            n = len(row['windows'])
            actual['dataset_items'] += n
            actual['hdf5_slices'] += len(row['slices'])
            actual['cache_encoder'] += 2 * ((n + 7) // 8)
            actual['cache_image_rows'] += 20 * n
            actual['window_cache'] += 1
        actual['source_sha'] += 5
        actual['hdf5_opens'] += 18
        def cache_event(t, role):
            casts.append(dict(operation='cache_scope', probe=probe, task=t, role=role))
            return dict(event='cache', probe=probe, task=t, role=role)
        events.extend(cache_event(t, role) for t, role in roles)
        events.extend(dict(event='source', probe=probe, seed=s, arm=a) for s in p.SEEDS for a in p.ARMS[1:])
        events.append(cache_event(probe, 'meta_support'))
        events.extend(dict(event='target', probe=probe, seed=s, arm=a) for s in p.SEEDS for a in p.ARMS)
        for seed in p.SEEDS:
            authority = profile['factory'](seed, public)
            before = authority[p.A].template
            initial = e.previous.tensor_hash(before.state_dict())
            for arm in p.ARMS:
                c.equal(e.previous.tensor_hash(authority[arm].template.state_dict()), initial, 'all arm CPU initial weights')
            c.equal(cohorts[probe, seed], initial, 'paired CPU initialization')
            bc, rr, tg = plans(probe, seed, lookup, tasks)
            references, prefix = {}, []
            for arm in p.ARMS[1:]:
                identity = dict(probe=probe, seed=seed, arm=arm)
                row = source[probe, seed, arm]
                c.equal(row['checkpoint']['path'], str(e.checkpoint_path(cfg, 'source', (probe, seed, arm)).resolve()), 'source checkpoint namespace')
                cp = e.previous.load_checkpoint(row['checkpoint'], gate)
                model = authority[arm].template
                if arm == p.C:
                    checkpoint_check(cp, model, identity, 200, before, c)
                else:
                    c.equal(cp['identity'], identity, 'Reptile source identity')
                    c.equal(cp['updates'], 200, 'Reptile last200')
                    c.equal(cp['optimizer'], None, 'no Reptile outer Adam state')
                    c.equal(cp['initial_hash'], initial, 'Reptile initialization')
                    c.equal(cp['initial_frozen'], e.previous.frozen_hash(before), 'Reptile original frozen signature')
                    model.load_state_dict(cp['state_dict'], strict=True)
                    c.equal(e.previous.frozen_hash(model), e.previous.frozen_hash(before), 'Reptile frozen signature')
                    for n, val in model.state_dict().items():
                        c.require(bool(torch.isfinite(val).all()), 'finite source state')
                        if n.endswith('fusion.0.weight'):
                            c.require(torch.equal(val[:, -3:], before.state_dict()[n][:, -3:]), 'zero XYZ weights')
                c.equal(cp['parameter_names'], [n for n, _ in profile['validate'](model)], 'source route')
                c.equal(cp['final_hash'], e.previous.tensor_hash(model.state_dict()), 'source final signature')
                c.equal(row['final_hash'], cp['final_hash'], 'source checkpoint signature')
                references[arm] = row['checkpoint']
                actual['source_checkpoints'] += 1
                journal = Path(cfg['output'])/'train'/f'source-{probe}-{seed}-{arm}.jsonl'
                c.equal(row['journal'], e.pin(journal), 'durable outer journal SHA')
                records = read_jsonl(journal)
                c.equal(len(records), 200, 'last200 journal coverage')
                for index, record in enumerate(records):
                    use_bc = arm == p.C or (arm == p.W and index < 140)
                    phase = 'bc' if use_bc else 'reptile'
                    c.equal(record['update'], index+1, 'outer update sequence')
                    c.equal(record['phase'], phase, 'outer phase chronology')
                    c.equal(record['batch_sha256'], e.previous.json_hash((bc if use_bc else rr)[index]), 'independent source indices')
                    signature = record['prefix_signature']
                    if use_bc and index < 140:
                        c.require(isinstance(signature, str) and len(signature) == 64
                                  and set(signature) <= set('0123456789abcdef'), 'prefix signature')
                        if arm == p.C:
                            prefix.append(signature)
                        else:
                            c.equal(signature, prefix[index], 'warm prefix tensor/Adam state byte equality')
                            prefix_checks += 1
                    else:
                        c.equal(signature, None, 'prefix scope')
                    audit_telemetry(record['telemetry'], phase, tasks, c)
                    actual['source_outer'] += 1
                    actual['source_'+phase+'_outer'] += 1
                    actual['source_backward'] += 8 if use_bc else 80
                    actual['source_forward'] += 8 if use_bc else 80
                    actual['source_inner'] += 0 if use_bc else 80
            for arm in p.ARMS:
                identity = dict(probe=probe, seed=seed, arm=arm)
                row = target[probe, seed, arm]
                model = authority[arm].template
                c.equal(row['checkpoint']['path'], str(e.checkpoint_path(cfg, 'target', (probe, seed, arm)).resolve()), 'target checkpoint namespace')
                cp = e.previous.load_checkpoint(row['checkpoint'], gate)
                c.equal(row['source_checkpoint'], references.get(arm), 'CPU initializer source checkpoint')
                c.equal(row['batch_hash'], e.previous.json_hash(tg), 'identical500 target batch indices')
                c.equal(row['initial_hash'], e.previous.tensor_hash(model.state_dict()), 'target origin state')
                c.equal(row['frozen'], e.previous.frozen_hash(model), 'target frozen origin')
                c.equal(row['updates'], 500, 'target last500')
                c.require(len(row['losses']) == 500 and all(math.isfinite(x) and x >= 0 for x in row['losses']),
                          'one observed loss per target step')
                target_model = authority[arm].instantiate(profile['spis'][probe]).policy
                checkpoint_check(cp, target_model, identity, 500, model, c)
                actual['target_checkpoints'] += 1
                for key in ('target_updates', 'target_forward', 'target_backward'):
                    actual[key] += 500
    actual['spatial_readout'] = 2 * (actual['source_forward'] + actual['target_forward'])
    c.equal(raw['events'], events, 'no contact with probe support before nine admitted last200')
    c.equal([x for x in raw['payload_events'] if x.get('operation') == 'cache_scope'], casts,
            'cache access agrees with barrier')
    c.equal(raw['ledger']['caps'], e.caps(cfg), 'signed operation caps')
    c.equal(raw['ledger']['counts'], {k: dict(attempted=v, completed=v) for k, v in actual.items()}, 'all actual counters')
    c.require(raw['ledger']['elapsed_seconds'] <= cfg['runtime']['training_and_cache_wall_seconds_max'], 'training wall')
    return dict(status=e.AUDIT_STATUS, checks=c.count, source_checkpoint_count=18, target_checkpoint_count=24,
                warm_prefix_matches=prefix_checks, actual_operations=actual, targets=raw['targets'],
                train_initial_reads=0, train_native_steps=0, probe_query_reads=0, automatic_retry=False)


def main():
    from experiments import libero_v3_adam_reptile_freeze as freeze

    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'fresh CPU audit requires hidden CUDA')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg, bound = freeze.validate(args.binding, 'train')
    root = Path(cfg['output'])/'train'
    process = json.loads((root/'process.json').read_text())
    claim = json.loads((root.parent/'train-started.json').read_text())
    p.require(claim == dict(stage='train', binding=e.pin(args.binding), pid=process['pid'], no_automatic_retry=True)
              and process['pid'] != os.getpid() and process['binding'] == claim['binding']
              and process['training'] == e.pin(root/'training.json'), 'training lineage differs')
    raw = json.loads((root/'training.json').read_text())
    inputs = bound['inputs']
    gate = e.PayloadGate(cfg, inputs, audit=True)
    with gate.installed(), zero_update_guard(), torch.no_grad():
        item = inputs['public_weights']
        public = e.previous.load_checkpoint(item, gate)
        report = audit_training(cfg, raw, real_profile(cfg), public, gate=gate, expected_inputs=inputs)
    e.previous.durable_json(root/e.AUDIT_OUTPUT, {**report, 'training': process['training'],
                                                  'binding': claim['binding'], 'pid': os.getpid()})
    print(json.dumps({k: v for k, v in report.items() if k != 'targets'}), flush=True)


if __name__ == '__main__':
    main()
