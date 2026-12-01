"""Fresh CPU audits of admitted slices, actual operations and final artifacts.

No simulator, source HDF5, original initial bank, model forward, gradient query
or optimizer is used. Numerical first-order correctness is covered separately
by the frozen adapter tests; this audit does not claim a gradient reexecution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import zipfile

import numpy as np
import torch

from experiments import libero_v3_source_abc_execution as e


class Checks:
    def __init__(self):self.count = 0
    def equal(self, a, b, message):
        self.count += 1; e.require(a == b, message)
    def require(self, value, message):
        self.count += 1; e.require(value, message)


def ledger_check(value, expected, cfg, stage, checks):
    checks.equal(value['caps'], e.caps(cfg, stage), 'frozen caps changed')
    checks.equal(set(value['counts']), set(value['caps']), 'ledger keys changed')
    for key, cap in value['caps'].items():
        row = value['counts'][key]
        checks.require(type(row['attempted']) is int and type(row['completed']) is int
            and 0 <= row['completed'] == row['attempted'] <= cap, 'failed/excess call: ' + key)
        if key in expected:checks.equal(row['completed'], expected[key], 'actual call total: ' + key)
    checks.require(0 <= value['elapsed_seconds'] <= cfg['runtime'][
        'training_and_cache_wall_seconds_max' if stage == 'train' else 'closed_loop_wall_seconds_max'], 'wall cap')


def optimizer_check(cp, model, steps, checks):
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    checks.equal(cp['parameter_names'], names, 'optimizer includes frozen/wrong parameters')
    state = cp['optimizer']; groups = state['param_groups']
    checks.equal(len(groups), 1, 'one Adam group')
    g = groups[0]
    for key, value in dict(lr=3e-4, betas=(.9, .999), eps=1e-8, weight_decay=0., amsgrad=False, maximize=False).items():
        checks.equal(g[key], value, 'Adam setting ' + key)
    checks.equal(g['params'], list(range(len(names))), 'optimizer route order')
    checks.equal(set(state['state']), set(g['params']), 'complete Adam states')
    shapes = dict(model.named_parameters())
    for index, name in enumerate(names):
        item = state['state'][index]
        checks.equal(set(item), {'step', 'exp_avg', 'exp_avg_sq'}, 'Adam state schema')
        checks.equal(float(item['step']), float(steps), 'actual Adam step differs')
        for key in ['exp_avg', 'exp_avg_sq']:
            checks.require(item[key].shape == shapes[name].shape and item[key].dtype == torch.float32
                and bool(torch.isfinite(item[key]).all()), 'Adam moment shape/dtype/finiteness')
        if name.endswith('fusion.0.weight'):
            checks.equal(int(torch.count_nonzero(item['exp_avg'][:, -3:])), 0, 'zeroXYZ momentum')
            checks.equal(int(torch.count_nonzero(item['exp_avg_sq'][:, -3:])), 0, 'zeroXYZ second moment')


def checkpoint_check(cp, model, identity, steps, initial, checks):
    checks.equal(cp['identity'], identity, 'checkpoint identity')
    checks.equal(cp['updates'], steps, 'checkpoint update total')
    checks.equal(cp['initial_hash'], e.tensor_hash(initial.state_dict()), 'checkpoint initial weights')
    before = initial.state_dict(); final = cp['state_dict']
    checks.equal(set(before), set(final), 'checkpoint state names')
    active = {n for n, p in initial.named_parameters() if p.requires_grad}
    frozen = {n: v for n, v in before.items() if n not in active}
    checks.equal(cp['initial_frozen'], e.frozen_hash(initial.template if hasattr(initial, 'template') else initial), 'initial frozen signature')
    for name, value in final.items():
        checks.require(value.shape == before[name].shape and value.dtype == before[name].dtype
            and bool(torch.isfinite(value).all()), 'checkpoint tensor schema')
        if name not in active:checks.require(torch.equal(value, before[name]), 'frozen parameter/BN/buffer changed: ' + name)
        if name.endswith('fusion.0.weight'):checks.require(torch.equal(value[:, -3:], before[name][:, -3:]), 'zeroXYZ weight changed')
    checks.equal(cp['final_hash'], e.tensor_hash(final), 'checkpoint tensor hash')
    optimizer_check(cp, model, steps, checks)
    model.load_state_dict(final, strict=True)


def cache_check(row, cfg, checks):
    task, role = row['task'], row['role']
    checks.require(task in e.science.SOURCES and role in ['meta_support', 'meta_query'], 'sealed cache role')
    demos = range(30) if role == 'meta_support' else range(30, 50)
    checks.equal(set(row['demonstration_lengths']), {str(i) for i in demos}, 'demo role indices')
    expected = []
    for demo in demos:
        length = row['demonstration_lengths'][str(demo)]
        checks.require(type(length) is int and length >= 2, 'demo length')
        expected.extend(dict(demonstration_index=demo, start=t, valid_length=min(10, length - t)) for t in range(1, length, 10))
    checks.equal(row['windows'], expected, 'causal t>=1 window enumeration/mask')
    checks.require(0 < len(expected) <= 1024, 'cache window cap')
    slices = []
    for w in expected:
        for field in e.science.HDF5_FIELDS:
            offset = 0 if field == 'actions' else -1
            slices.append(dict(member=f"/data/demo_{w['demonstration_index']}/{field}", start=w['start'] + offset,
                stop=w['start'] + w['valid_length'] + offset))
    checks.equal(row['slices'], slices, 'exact five public slices, t0 action excluded')
    checks.equal(row['access']['t0_excluded'], True, 'causal access receipt')
    checks.equal(row['access']['simulator_state_access'], False, 'no simulator state in cache')
    checks.equal(row['access']['demonstration_indices'], list(demos), 'role access receipt')
    size = len(expected) * 10 * (2 * 512 * 4 * 4 * 4 + (7 + 2 + 7) * 4 + 1)
    checks.equal(row['payload_bytes'], size, 'feature cache bytes')
    checks.require(len(row['cache_hash']) == 64 and set(row['array_hashes']) ==
        {'agentview_features', 'eye_in_hand_features', 'joint_states', 'gripper_states', 'actions', 'valid_mask'}, 'feature receipt schema')


def independent_schedule(seed, probe, caches, source):
    generator = torch.Generator(device='cpu')
    generator.manual_seed((seed + 1000003 + 100000 * probe) if source else (777 + seed + 10000 * probe))
    tasks = [t for t in e.science.SOURCES if t != probe]
    result = []
    for _ in range(50 if source else 500):
        row = {}
        if source:
            for task in tasks:
                for role in ['meta_support', 'meta_query']:
                    n = len(caches[(probe, task, role)]['windows'])
                    row[str(task) + ':' + role] = torch.randint(0, n, (8,), generator=generator, device='cpu').tolist()
        else:
            n = len(caches[(probe, probe, 'meta_support')]['windows'])
            row['support'] = torch.randint(0, n, (8,), generator=generator, device='cpu').tolist()
        result.append(row)
    return result


def audit_training(cfg, raw, profile, public, *, gate, expected_inputs):
    c = Checks()
    c.equal(raw['status'], 'complete_source_ABC_training_pending_independent_audit', 'complete training required')
    c.equal(raw['profile'], profile['name'], 'research/synthetic profile separation')
    c.equal(raw['policy_parameters'], profile['policy_parameters'], 'Policy capacity')
    c.equal(raw['generator_parameters'], profile['generator_parameters'], 'generator capacity')
    c.equal(raw['no_automatic_retry'], True, 'no retry')
    c.equal(raw['denied_payloads'], [], 'payload denial during complete training')
    c.equal([f['probe'] for f in raw['folds']], [0, 1], 'fold coverage')
    caches = {}; expected_events = []; items = 0; encoder = 0; query_calls = 0
    for fold in raw['folds']:
        probe = fold['probe']; source_tasks = [t for t in e.science.SOURCES if t != probe]
        order = [(t, r) for t in source_tasks for r in ['meta_support', 'meta_query']] + [(probe, 'meta_support'), (probe, 'meta_query')]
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
        expected_events.append(dict(event='cache_admitted', probe=probe, task=probe, role='meta_query'))
        query_calls += 9 * math.ceil(len(caches[(probe, probe, 'meta_query')]['windows']) / 8)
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
                frames = sum(w['valid_length'] for w in caches[(probe, probe, 'meta_query')]['windows'])
                c.equal(row['query']['valid_frames'], frames, 'last500 descriptive query frames')
                c.require(row['query']['selection'] is False and np.isfinite(row['query']['loss']) and row['query']['loss'] >= 0, 'query no selection')
    P, G = profile['policy_parameters'], profile['generator_parameters']
    expected = dict(generator_instances=18, cache_models=2, source_outer=600, source_data_gradients=4800, generator_vjp=2400, source_inner=1200,
        target_updates=9000, target_backward=9000, source_forward=4800, target_forward=9000, query_forward=query_calls,
        spatial_readout=2 * (13800 + query_calls), cache_encoder=encoder, cache_image_rows=items * 20,
        window_cache=20, dataset_items=items, hdf5_opens=40, hdf5_slices=items * 5, source_sha=10,
        public_sha=1, public_load=1, source_checkpoints=12, target_checkpoints=18, frozen_checks=6052,
        source_gradient_coordinates=4800*P, generator_gradient_coordinates=2400*G, source_inner_coordinates=1200*P,
        source_outer_coordinates=600*G, target_update_coordinates=9000*P, initial_reads=0, native_steps=0, sealed_role_reads=0)
    ledger_check(raw['ledger'], expected, cfg, 'train', c)
    return dict(status='passed_independent_v3_ABC_training_audit', checks=c.count,
        original_HDF5_reads=0, original_initial_reads=0, source_payload_SHA=0, model_forwards=0, gradients=0, optimizer_updates=0,
        new_checkpoint_reads=30, actual_operations=expected, numerical_gradient_reexecution=False,
        scope='independent source indices, traced operations, initialization/frozen tensors and final Adam states')


def independent_decision(rows):
    totals = {a: sum(int(r['success']) for r in rows if r['arm'] == a) for a in e.ARMS}
    result = {}
    for other in [e.ARMS[0], e.ARMS[2]]:
        differences = {(p, s): sum(int(r['success']) * (1 if r['arm'] == e.ARMS[1] else -1)
            for r in rows if r['probe_task'] == p and r['seed'] == s and r['arm'] in [other, e.ARMS[1]])
            for p in [0, 1] for s in e.SEEDS}
        seeds = {str(s): sum(differences[(p, s)] for p in [0, 1]) for s in e.SEEDS}
        probes = {str(p): sum(differences[(p, s)] for s in e.SEEDS) for p in [0, 1]}
        net = totals[e.ARMS[1]] - totals[other]
        gates = dict(net_at_least6=net >= 6, each_seed_nonregressing=min(seeds.values()) >= 0,
            at_least2_strict_winning_seeds=sum(v >= 1 for v in seeds.values()) >= 2,
            each_probe_not_below_minus3=min(probes.values()) >= -3)
        result[other] = dict(net=net, per_seed=seeds, per_probe=probes, gates=gates, passed=all(gates.values()))
    return dict(stage='source_internal_probe', totals=totals, comparisons=result,
        passed=all(v['passed'] for v in result.values()), validation_authorized=False,
        heldout_authorized=False, active_SPT_accepted=False, module_registered=False)


def read_episode(item, gate):
    with gate.operation(item['path'], 'hash'):e.require(e.pin(item['path']) == item, 'episode SHA differs')
    expected = set(e.SHAPES) | {'actions', 'rewards', 'terminated', 'truncated'}
    with gate.operation(item['path'], 'load'):
        with zipfile.ZipFile(item['path']) as z:
            names = [r.filename for r in z.infolist()]
            e.require(len(names) == len(set(names)) == len(expected) and set(names) == {n + '.npy' for n in expected}
                and sum(r.file_size for r in z.infolist()) <= 31_000_000, 'episode archive envelope')
        with np.load(item['path'], allow_pickle=False) as z:return {k: z[k] for k in expected}


def audit_evaluation(cfg, raw, training, *, gate, expected_profile):
    from experiments.audit_libero_flip_replay import independent_summary
    c = Checks(); rows = raw['rows']; reset_refs = {}; actions = 0
    c.equal(raw['status'], 'complete_source_ABC_360_pending_independent_audit', 'full360 completion')
    c.equal(raw['profile'], expected_profile, 'eval profile differs')
    c.equal(raw['no_automatic_retry'], True, 'eval no retry')
    c.equal(len(rows), 360, '360 rows')
    targets = {(r['probe'], r['seed'], r['arm']): r['checkpoint'] for r in training['targets']}
    for row, job in zip(rows, e.science.episodes()):
        for k, v in job.items():c.equal(row[k], v, 'episode identity/order')
        c.require(type(row['success']) is bool and type(row['terminal_step']) is int and 1 <= row['terminal_step'] <= 300, 'endpoint types')
        c.equal(row['checkpoint'], targets[(row['probe_task'], row['seed'], row['arm'])], 'audited last500 only')
        c.equal(row['reset_zero_steps'], 5, 'zero stabilization count')
        a = read_episode(row['archive'], gate); n = row['terminal_step']; actions += n
        for k, shape in e.SHAPES.items():
            c.require(a[k].shape == (n + 1, *shape) and a[k].dtype == (np.uint8 if k.endswith('rgb') else np.float32)
                and np.isfinite(a[k]).all(), 'public trajectory array')
        c.require(a['actions'].shape == (n, 7) and a['actions'].dtype == np.float32 and np.isfinite(a['actions']).all()
            and np.max(np.abs(a['actions'])) <= 1, 'actions schema')
        c.require(a['rewards'].shape == (n,) and a['rewards'].dtype == np.float64 and np.isfinite(a['rewards']).all(), 'reward schema')
        for k in ['terminated', 'truncated']:c.require(a[k].shape == (n,) and a[k].dtype == bool and not a[k][:-1].any(), 'no steps after done')
        c.equal(bool(a['terminated'][-1]), row['success'], 'success flag')
        c.equal(bool(a['truncated'][-1]), not row['success'], 'timeout flag')
        if not row['success']:c.equal(n, 300, 'failed episode reaches300')
        summaries = []
        for i in range(n + 1):
            s = independent_summary({k: a[k][i] for k in e.SHAPES})
            summaries.append({k: s[k] for k in ['observation_sha256', 'component_sha256']})
        c.equal(summaries[0], row['reset'], 'independent reset digest')
        c.equal(summaries[-1], row['terminal'], 'independent terminal digest')
        c.equal(e.json_hash(summaries), row['observation_sequence_sha256'], 'all intermediate public observation digests')
        key = (row['probe_task'], row['seed'], row['initial_state_index'])
        if key in reset_refs:c.equal(summaries[0], reset_refs[key], 'ABC strict reset pairing')
        else:reset_refs[key] = summaries[0]
    c.equal([r['probe'] for r in raw['initial_access']], [0, 1], 'only2 source banks')
    for row in raw['initial_access']:
        c.equal(row['numeric_rows_decoded'], list(range(20)), 'initial rows0..19 only')
        c.equal(row['skipped_rows_numerically_decoded'], [], 'sealed rows never decoded')
        c.equal(row['used_pickle_or_torch_deserialization'], False, 'selective initial decoder')
    expected = dict(models=18, checkpoint_sha=18, checkpoint_load=18, weight_checks=36, adapters=18, resets=360,
        episodes=360, stabilization_steps=1800, native_steps=actions+1800, policy_forward=actions, policy_actions=actions,
        frozen_encoder=actions*2, spatial_readout=actions*2, observations=actions+360, initial_reads=2, numeric_rows=40,
        hdf5_reads=0, backwards=0, optimizer_updates=0, extra_render_calls=0, sealed_role_reads=0)
    ledger_check(raw['ledger'], expected, cfg, 'eval', c)
    decision = independent_decision(rows); c.equal(raw['decision'], decision, 'independent paired gate')
    return dict(status='passed_independent_v3_ABC_360_audit', checks=c.count, decision=decision,
        original_initial_bank_reads=0, original_HDF5_reads=0, native_steps=0, model_forwards=0, optimizer_updates=0,
        actual_operations=expected, validation_authorized=False, heldout_authorized=False)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['train', 'eval'], required=True)
    args = parser.parse_args(); e.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'audit must be a fresh CPU process')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cfg, binding = e.preflight(e.science.CONFIG, e.binding_path(args.stage), args.stage)
    base = Path(cfg['output']); gate = e.PayloadGate()
    process_path = base / args.stage / 'process.json'
    process = json.loads(process_path.read_text())
    claim = json.loads((base / (args.stage + '-started.json')).read_text())
    e.require(claim == dict(stage=args.stage, binding=e.pin(e.binding_path(args.stage)), pid=process['pid'], no_automatic_retry=True), 'primary single-execution claim differs')
    e.require(process['science'] == e.pin(e.science.CONFIG) and process['binding'] == e.pin(e.binding_path(args.stage))
        and process['contract'] == e.pin(e.CONTRACT) and process['pid'] != os.getpid()
        and process['device'] == 'cuda:0' and process['dtype'] == 'float32'
        and process['deterministic'] is True and process['matmul_TF32'] is process['cudnn_TF32'] is False
        and process['torch_threads'] == process['interop_threads'] == 1
        and process['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        and all(v == '1' for v in process['CPU_thread_environment'].values()), 'primary runtime differs')
    from experiments.libero_action_component_audit_execution import zero_update_guard
    with gate.installed(), zero_update_guard():
        training = json.loads((base / 'train/training.json').read_text())
        if args.stage == 'train':
            from experiments.run_libero_v3_source_abc import real_profile
            item = e.declared_inputs(cfg)['public_weights']
            with gate.operation(item['path'], 'hash'):e.require(e.pin(item['path']) == {k:item[k] for k in ['path', 'sha256']}, 'audit public provenance')
            with gate.operation(item['path'], 'load'):public = torch.load(item['path'], map_location='cpu', weights_only=True)
            report = audit_training(cfg, training, real_profile(cfg), public, gate=gate, expected_inputs=e.declared_inputs(cfg))
            raw = base / 'train/training.json'; status = 'complete_independently_audited_v3_ABC_training'
        else:
            raw = base / 'eval/evaluation.json'
            report = audit_evaluation(cfg, json.loads(raw.read_text()), training, gate=gate, expected_profile='fixed_v3')
            journal = [json.loads(line) for line in (base / 'eval/episodes.jsonl').read_text().splitlines()]
            e.require(journal == json.loads(raw.read_text())['rows'], 'episode journal mismatch')
            status = 'complete_independently_audited_v3_ABC_360'
        e.require(process['ledger'] == json.loads(raw.read_text())['ledger'], 'primary process ledger differs')
    e.write_new(raw.parent / 'independent-audit.json', dict(**report, raw=e.pin(raw), primary_process=e.pin(process_path), binding=e.pin(e.binding_path(args.stage)), pid=os.getpid()))
    proof = dict(status=status, training=e.pin(raw), audit=e.pin(raw.parent / 'independent-audit.json')) if args.stage == 'train' else dict(
        status=status, evaluation=e.pin(raw), audit=e.pin(raw.parent / 'independent-audit.json'), decision=report['decision'])
    e.write_new(raw.parent / 'completion.json', proof); print(json.dumps(report))


if __name__ == '__main__':main()
