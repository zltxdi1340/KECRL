"""Independent CPU audit v2; no probe query or source HDF5 is reopened."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import numpy as np
import torch

from experiments import libero_v3_source_abc_training_v2 as e
from experiments import audit_libero_v3_source_abc as previous

Checks, cache_check = previous.Checks, previous.cache_check
checkpoint_check, independent_schedule = previous.checkpoint_check, previous.independent_schedule


def ledger_check(value, expected, cfg, stage, checks):
    checks.equal(value['caps'], e.caps(cfg, stage), 'v2 caps changed')
    checks.equal(set(value['counts']), set(value['caps']), 'ledger keys changed')
    for key, cap in value['caps'].items():
        row = value['counts'][key]
        checks.require(type(row['attempted']) is int and type(row['completed']) is int
            and 0 <= row['completed'] == row['attempted'] <= cap, 'failed/excess call: ' + key)
        if key in expected:checks.equal(row['completed'], expected[key], 'actual total: ' + key)
    checks.require(0 <= value['elapsed_seconds'] <= cfg['runtime']['training_and_cache_wall_seconds_max'], 'wall cap')


def audit_training(cfg, raw, profile, public, *, gate, expected_inputs):
    c = Checks()
    c.equal(raw['status'], e.TRAIN_STATUS, 'complete v2 training required')
    c.equal(raw['probe_query_allowed'], False, 'probe query must remain sealed')
    c.equal(raw['profile'], profile['name'], 'research/synthetic profile separation')
    c.equal(raw['policy_parameters'], profile['policy_parameters'], 'Policy capacity')
    c.equal(raw['generator_parameters'], profile['generator_parameters'], 'generator capacity')
    c.equal(raw['no_automatic_retry'], True, 'no retry')
    c.equal(raw['denied_payloads'], [], 'payload denial during complete training')
    c.equal([f['probe'] for f in raw['folds']], [0, 1], 'fold coverage')
    caches = {}; expected_events = []; items = 0; encoder = 0; query_calls = 0
    for fold in raw['folds']:
        probe = fold['probe']; source_tasks = [t for t in e.science.SOURCES if t != probe]
        order = [(t, r) for t in source_tasks for r in ['meta_support', 'meta_query']] + [(probe, 'meta_support')]
        c.equal([(r['task'], r['role']) for r in fold['caches']], order, 'fold cache order')
        for row in fold['caches']:
            cache_check(row, cfg, c); caches[(probe, row['task'], row['role'])] = row
            c.equal(row['source'], expected_inputs['sources'][str(row['task'])], 'cache source declaration')
            n = len(row['windows']); items += n; encoder += 2 * math.ceil(n / 8)
        peak = sum(r['payload_bytes'] for r in fold['caches'])
        c.equal(fold['peak_cache_bytes'], peak, 'cache peak sum')
        c.require(peak <= cfg['runtime']['feature_cache_limit_bytes'], 'fold cache cap')
        expected_events.extend(dict(event='cache_admitted', probe=probe, task=t, role=r) for t, r in order[:8])
        expected_events.extend(dict(event='source50_complete', probe=probe, seed=s, arm=a) for s in e.SEEDS for a in e.ARMS[1:])
        expected_events.append(dict(event='cache_admitted', probe=probe, task=probe, role='meta_support'))
        expected_events.extend(dict(event='target500_complete', probe=probe, seed=s, arm=a) for s in e.SEEDS for a in e.ARMS)
    c.equal(raw['events'], expected_events, 'probe source50/target500 barriers')
    expected_source = [(p, s, a) for p in [0, 1] for s in e.SEEDS for a in e.ARMS[1:]]
    expected_target = [(p, s, a) for p in [0, 1] for s in e.SEEDS for a in e.ARMS]
    c.equal([(r['probe'], r['seed'], r['arm']) for r in raw['sources']], expected_source, '12 source generators')
    c.equal([(r['probe'], r['seed'], r['arm']) for r in raw['targets']], expected_target, '18 target policies')
    expected_trace = []
    for probe, seed, arm in expected_source:
        for update in range(50):
            identity = dict(kind='source', probe=probe, seed=seed, arm=arm, update=update)
            for task in [t for t in e.science.SOURCES if t != probe]:
                expected_trace.extend(dict(**identity, operation='source_data_gradients', task=task, coordinates=profile['policy_parameters']) for _ in range(2))
                expected_trace.append(dict(**identity, operation='generator_vjp', task=task, coordinates=profile['generator_parameters']))
            expected_trace.append(dict(**identity, operation='source_outer', coordinates=profile['generator_parameters']))
    # Primary runs source then adaptation per fold, so interleave trace blocks.
    trace = []
    for probe in [0, 1]:
        trace.extend(r for r in expected_trace if r['probe'] == probe)
        trace.extend(dict(kind='target', probe=probe, seed=s, arm=a, operation='target_updates', coordinates=profile['policy_parameters'])
            for s in e.SEEDS for a in e.ARMS for _ in range(500))
    c.equal(raw['autograd_trace'], trace, 'actual functional gradients/VJPs/Adam operation trace')
    for probe in [0, 1]:
        for seed in e.SEEDS:
            generators = profile['factory'](seed, public)
            for arm in e.ARMS[1:]:
                row = next(r for r in raw['sources'] if (r['probe'], r['seed'], r['arm']) == (probe, seed, arm))
                plan = independent_schedule(seed, probe, caches, True)
                c.equal(row['batch_plan'], plan, 'B/C source batch indices')
                c.equal(row['batch_hash'], e.json_hash(plan), 'source sampler signature')
                c.equal(row['updates'], 50, 'actual source50')
                c.equal(len(row['history']), 50, 'source50 history')
                for item in row['history']:
                    for key, value in dict(arm=arm, source_spi_count=4, generator_optimizer_updates=1,
                        data_gradient_calls=8, generator_vjp_calls=4, disposable_policy_sgd_updates=4 if arm == e.ARMS[1] else 0).items():
                        c.equal(item[key], value, 'source step receipt')
                    c.require(np.isfinite(item['outer_gradient_norm']), 'finite outer gradient norm')
                model = generators[arm]; cp = e.load_checkpoint(row['checkpoint'], gate)
                context = cp['state_dict']['context_to_action_head.weight']
                used = {i for t in e.science.SOURCES if t != probe for i, x in enumerate(profile['spis'][t].initialization_state['context']) if x != 0}
                unused = [i for i in range(11) if i not in used]
                c.equal(int(torch.count_nonzero(context[:, unused])), 0, 'unseen context columns cannot receive source updates')
                context_index = cp['parameter_names'].index('context_to_action_head.weight')
                for key in ['exp_avg', 'exp_avg_sq']:
                    c.equal(int(torch.count_nonzero(cp['optimizer']['state'][context_index][key][:, unused])), 0, 'unseen context momentum')
                checkpoint_check(cp, model, dict(probe=probe, seed=seed, arm=arm), 50, model, c)
                c.equal(row['initial_hash'], cp['initial_hash'], 'source initial receipt')
                c.equal(row['frozen'], cp['initial_frozen'], 'source frozen receipt')
            for arm in e.ARMS:
                row = next(r for r in raw['targets'] if (r['probe'], r['seed'], r['arm']) == (probe, seed, arm))
                generator = generators[arm]; model = generator.instantiate(profile['spis'][probe]).policy
                plan = independent_schedule(seed, probe, caches, False)
                c.equal(row['batch_plan'], plan, 'ABC target batches')
                c.equal(row['batch_hash'], e.json_hash(plan), 'target sampler signature')
                c.equal(row['updates'], 500, 'target500 receipt')
                c.equal(row['initializer_device'], 'cpu', 'canonical target initialization')
                c.require(len(row['losses']) == 500 and np.isfinite(row['losses']).all() and min(row['losses']) >= 0, '500 finite losses')
                cp = e.load_checkpoint(row['checkpoint'], gate)
                checkpoint_check(cp, model, dict(probe=probe, seed=seed, arm=arm), 500, model, c)
                c.equal(row['initial_hash'], cp['initial_hash'], 'target generated initial receipt')
                c.equal(row['frozen'], cp['initial_frozen'], 'target frozen receipt')
                c.require('query' not in row, 'probe query result forbidden')
    P, G = profile['policy_parameters'], profile['generator_parameters']
    expected = dict(generator_instances=18, cache_models=2, source_outer=600, source_data_gradients=4800, generator_vjp=2400, source_inner=1200,
        target_updates=9000, target_backward=9000, source_forward=4800, target_forward=9000, query_forward=query_calls,
        spatial_readout=2 * (13800 + query_calls), cache_encoder=encoder, cache_image_rows=items * 20,
        window_cache=18, dataset_items=items, hdf5_opens=36, hdf5_slices=items * 5, source_sha=10,
        public_sha=1, public_load=1, source_checkpoints=12, target_checkpoints=18, frozen_checks=6052,
        source_gradient_coordinates=4800*P, generator_gradient_coordinates=2400*G, source_inner_coordinates=1200*P,
        source_outer_coordinates=600*G, target_update_coordinates=9000*P, initial_reads=0, native_steps=0, sealed_role_reads=0)
    ledger_check(raw['ledger'], expected, cfg, 'train', c)
    return dict(status=e.AUDIT_STATUS, probe_query_reads=0, checks=c.count,
        original_HDF5_reads=0, original_initial_reads=0, source_payload_SHA=0, model_forwards=0, gradients=0, optimizer_updates=0,
        new_checkpoint_reads=30, actual_operations=expected, numerical_gradient_reexecution=False,
        scope='independent source indices, traced operations, initialization/frozen tensors and final Adam states')


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    e.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'fresh CPU audit required')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cfg, _ = e.preflight(args.binding, 'train')
    base = Path(cfg['output']); raw_path = base / 'train/training.json'
    process_path = base / 'train/process.json'; process = json.loads(process_path.read_text())
    claim = json.loads((base / 'train-started.json').read_text())
    e.require(claim == dict(stage='train', binding=e.pin(args.binding), pid=process['pid'], no_automatic_retry=True), 'single-run claim differs')
    e.require(process['config'] == e.pin(e.CONFIG) and process['binding'] == e.pin(args.binding)
        and process['contract'] == e.pin(e.CONTRACT) and process['pid'] != os.getpid()
        and process['device'] == 'cuda:0' and process['dtype'] == 'float32'
        and process['deterministic'] is True and process['matmul_TF32'] is process['cudnn_TF32'] is False
        and process['torch_threads'] == process['interop_threads'] == 1
        and process['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        and all(v == '1' for v in process['CPU_thread_environment'].values()), 'primary runtime differs')
    from experiments.libero_action_component_audit_execution import zero_update_guard
    from experiments.run_libero_v3_source_abc_train_v2 import real_profile
    gate = e.PayloadGate()
    with gate.installed(), zero_update_guard():
        inputs = e.base.declared_inputs(cfg); item = inputs['public_weights']
        with gate.operation(item['path'], 'hash'):
            e.require(e.pin(item['path']) == {k:item[k] for k in ['path', 'sha256']}, 'audit public provenance')
        with gate.operation(item['path'], 'load'):public = torch.load(item['path'], map_location='cpu', weights_only=True)
        raw = json.loads(raw_path.read_text())
        report = audit_training(cfg, raw, real_profile(cfg), public, gate=gate, expected_inputs=inputs)
        e.require(process['ledger'] == raw['ledger'], 'process ledger differs')
    e.write_new(raw_path.parent / 'independent-audit.json', dict(**report, raw=e.pin(raw_path),
        primary_process=e.pin(process_path), binding=e.pin(args.binding), pid=os.getpid()))
    e.write_new(raw_path.parent / 'completion.json', dict(status=e.COMPLETE_STATUS,
        training=e.pin(raw_path), audit=e.pin(raw_path.parent / 'independent-audit.json')))
    print(json.dumps(dict(status=report['status'], checks=report['checks'])), flush=True)


if __name__ == '__main__':main()
