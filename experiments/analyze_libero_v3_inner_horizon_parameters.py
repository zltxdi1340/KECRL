"""CPU geometry of the 42 audited K1/K5 endpoints and logged source SGD steps."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch

from experiments import libero_v3_inner_horizon_execution as train
from experiments.libero_action_component_audit_execution import PayloadGate, zero_update_guard
from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
from src.skills.libero_pick_place_spt_v3 import validate_policy


ROOT = train.ROOT
A, K1, K5, C = train.ARMS
COHORTS = [(probe, seed) for probe in (0, 1) for seed in train.SEEDS]
TRAIN_EVIDENCE = ROOT / 'docs/evidence/libero-v3-inner-horizon-training-results-2026-12-02.json'
EVAL_EVIDENCE = ROOT / 'docs/evidence/libero-v3-inner-horizon-evaluation-results-2026-12-03.json'
TRAIN_EVIDENCE_SHA = '54f6110889b8a221d69e656a49c09c788824a53671104b424616ac5191f8f62d'
EVAL_EVIDENCE_SHA = '9e012bf561eba502fe70add78f390d1efbc03e14cc34d508740031ef6589fc05'
DEFAULT_OUTPUT = ROOT / 'results/libero-v3-inner-horizon-parameter-diagnostic-20261203-v1'
PREFIXES = {
    'visual_readout': 'visual_encoder.projection.',
    'fusion': 'fusion.',
    'frame_mlp': 'recurrent.',
    'action_head': 'action_head.',
}
BLOCKS = ('all_trainable', *PREFIXES)


def sha_reference(path, sha):
    return {'path': str(path), 'sha256': sha}


def read_pinned_json(path, reference):
    path = Path(path)
    train.require(path.resolve() == path and reference.get('path') == str(path), f'unexpected metadata path: {path}')
    raw = path.read_bytes()
    train.require(reference == sha_reference(path, hashlib.sha256(raw).hexdigest()), f'metadata SHA differs: {path}')
    return json.loads(raw)


def key(row, probe_field='probe'):
    return row[probe_field], row['seed'], row['arm']


def index_rows(rows, expected, probe_field='probe'):
    indexed = {key(row, probe_field): row for row in rows}
    train.require(len(rows) == len(indexed) == len(expected) and set(indexed) == set(expected)
                  and all(type(p) is int and type(s) is int for p, s, _ in indexed),
                  'missing, duplicate or unexpected checkpoint cohort')
    return indexed


def load_provenance():
    cfg, binding = train.preflight()
    training_ref = sha_reference(TRAIN_EVIDENCE, TRAIN_EVIDENCE_SHA)
    evaluation_ref = sha_reference(EVAL_EVIDENCE, EVAL_EVIDENCE_SHA)
    training = read_pinned_json(TRAIN_EVIDENCE, training_ref)
    evaluation = read_pinned_json(EVAL_EVIDENCE, evaluation_ref)
    train_root = Path(cfg['output']) / 'train'
    complete = read_pinned_json(train_root / 'completion.json', training['completion'])
    audit = read_pinned_json(train_root / 'independent-audit.json', training['independent_audit'])
    train.require(complete == dict(status=train.COMPLETE_STATUS, training=training['training'],
                                  audit=training['independent_audit'])
                  and audit['status'] == train.AUDIT_STATUS and audit['raw'] == training['training']
                  and train.pin(train.BINDING) == training['binding'] == audit['binding']
                  and audit['checks'] == 776212 and audit['new_checkpoint_reads'] == 42
                  and audit['identity_initializations_verified'] == 24 and audit['telemetry_scalar_recomputation'] is True,
                  'completed training and independent audit required')
    raw = read_pinned_json(train_root / 'training.json', audit['raw'])
    eval_root = ROOT / 'results/libero-v3-inner-horizon-gpu-uuid-eval-20261202-v3/eval'
    eval_audit = read_pinned_json(eval_root / 'independent-audit.json', evaluation['sources']['audit'])
    train.require(eval_audit['status'] == 'passed_independent_inner_horizon_480_audit'
                  and eval_audit['episodes'] == 480 and eval_audit['decision'] == evaluation['decision']
                  and eval_audit['binding'] == evaluation['binding']
                  and evaluation['all480_archives_verified_by_independent_process'] is True,
                  'completed evaluation audit required for paired outcome metadata')
    expected = [(p, s, arm) for p, s in COHORTS for arm in train.ARMS]
    sources = index_rows(raw['sources'], [k for k in expected if k[2] != A])
    targets = index_rows(raw['targets'], expected)
    outcomes = index_rows(evaluation['model_rows'], expected, 'probe_task')
    train.require(all(row['episodes'] == 20 and type(row['successes']) is int and 0 <= row['successes'] <= 20
                      for row in outcomes.values()) and all(
        sum(row['successes'] for k, row in outcomes.items() if k[2] == arm) == evaluation['decision']['successes'][arm]
        for arm in train.ARMS), 'paired success totals differ')
    declarations = {row['path']: row for row in training['checkpoints']}
    train.require(len(declarations) == len(training['checkpoints']) == 42
                  and set(declarations) == set(map(str, train.checkpoint_paths(cfg))), 'exact audited 42 paths required')
    evaluated = {row['checkpoint']['path']: row for row in eval_audit['checkpoints']}
    train.require(len(evaluated) == len(eval_audit['checkpoints']) == 24
                  and set(evaluated) == {r['checkpoint']['path'] for r in targets.values()}, 'exact evaluated endpoints required')
    cohorts = {(r['probe'], r['seed']): r for r in raw['initial_cohorts']}
    train.require(len(cohorts) == len(raw['initial_cohorts']) == 6 and set(cohorts) == set(COHORTS), 'exact initialization cohorts')
    return cfg, dict(sources=sources, targets=targets, outcomes=outcomes, cohorts=cohorts,
                     declarations=declarations, evaluated=evaluated,
                     references=dict(training_evidence=training_ref, evaluation_evidence=evaluation_ref,
                                     training_binding=training['binding'], training=training['training'],
                                     training_audit=training['independent_audit'], evaluation_audit=evaluation['sources']['audit'],
                                     training_code_dependencies=len(binding['code_dependencies'])))


@contextmanager
def readonly_compute():
    original = torch.nn.Module._call_impl
    original_inner = torch.optim.Adam.step

    def forbidden(*args, **kwargs):
        raise PermissionError('forward and optimizer updates forbidden in parameter diagnostic')

    with zero_update_guard(), torch.no_grad():
        torch.nn.Module._call_impl = torch.optim.Adam.step = forbidden
        try:
            yield
        finally:
            torch.nn.Module._call_impl = original
            torch.optim.Adam.step = original_inner


def read_endpoint(cfg, evidence, gate, phase, identity):
    probe, seed, arm = identity
    steps = {'source': 200, 'target': 500}[phase]
    row = evidence[phase + 's'][identity]
    path = Path(cfg['checkpoints']) / f'{phase}-{probe}-{seed}-{arm}-last{steps}.pt'
    ref = row['checkpoint']
    train.require(path.resolve() == path and ref == evidence['declarations'][str(path)], 'checkpoint declaration differs')
    checkpoint = train.load_checkpoint(ref, gate)
    state = checkpoint['state_dict']
    train.require(checkpoint['identity'] == dict(probe=probe, seed=seed, arm=arm)
                  and checkpoint['updates'] == row['updates'] == steps
                  and checkpoint['initial_hash'] == row['initial_hash']
                  and checkpoint['initial_frozen'] == row['frozen']
                  and checkpoint['final_hash'] == train.tensor_hash(state), 'checkpoint endpoint identity/signature differs')
    names = checkpoint['parameter_names']
    if phase == 'source':
        state = train.policy_state(state)
        train.require(all(n.startswith('template.') for n in names)
                      and train.tensor_hash(state) == row['policy_initialization_hash'], 'source template state differs')
        names = [n.removeprefix('template.') for n in names]
    else:
        evaluated = evidence['evaluated'][str(path)]
        train.require(evaluated == dict(checkpoint=ref, state_sha256=checkpoint['final_hash'],
                                       frozen_sha256=checkpoint['initial_frozen']), 'closure endpoint differs from evaluated model')
    train.require(len(names) == len(set(names)) and set(names) <= state.keys()
                  and all(state[n].device.type == 'cpu' and state[n].dtype == torch.float32
                          and bool(torch.isfinite(state[n]).all()) for n in names), 'unexpected trainable tensor route')
    frozen = {n: v for n, v in state.items() if n not in names}
    train.require(train.tensor_hash(frozen) == row['frozen'], 'frozen backbone/buffers differ')
    return state, names


def make_fixed_initial(policy_config, seed, target_state, names):
    # The seeded trainable tensors do not depend on the pretrained backbone.
    # Reuse the audited frozen tensors from last500 to verify the full init SHA.
    policy = make_visual_readout_policy_v3(policy_config, arm='spatial_coordinates_zero_xyz', seed=seed)
    train.require([n for n, _ in validate_policy(policy)] == names, 'seeded v3 parameter route differs')
    blank = policy.state_dict()
    train.require(blank.keys() == target_state.keys() and all(
        v.shape == target_state[n].shape and v.dtype == target_state[n].dtype for n, v in blank.items()), 'v3 state schema differs')
    return {n: v if n in names else target_state[n] for n, v in blank.items()}


def tensor_comparison(before, after, names):
    """Accumulate the Euclidean metrics in float64 including biases if listed."""
    sum_before, sum_after, sum_delta, dots = [], [], [], []
    for name in names:
        x, y = before[name], after[name]
        train.require(x.shape == y.shape and x.dtype == y.dtype, 'parameter shape/dtype differs: ' + name)
        x, y = x.reshape(-1).double(), y.reshape(-1).double()
        d = y - x
        sum_before.append(float(torch.dot(x, x)))
        sum_after.append(float(torch.dot(y, y)))
        sum_delta.append(float(torch.dot(d, d)))
        dots.append(float(torch.dot(x, y)))
    n = sum(before[name].numel() for name in names)
    train.require(n > 0, 'empty tensor group')
    xnorm, ynorm, delta = (math.sqrt(math.fsum(values)) for values in (sum_before, sum_after, sum_delta))
    cosine = math.fsum(dots) / (xnorm * ynorm) if xnorm and ynorm else None
    return dict(coordinates=n, before_l2=xnorm, after_l2=ynorm, delta_l2=delta, delta_rms=delta/math.sqrt(n),
                delta_over_before=delta/xnorm if xnorm else None, norm_ratio=ynorm/xnorm if xnorm else None,
                cosine=max(-1., min(1., cosine)) if cosine is not None else None)


def groups_for(names):
    groups = {label: [n for n in names if n.startswith(prefix)] for label, prefix in PREFIXES.items()}
    train.require(all(groups.values()) and sum(map(len, groups.values())) == len(names), 'v3 group partition differs')
    return {'all_trainable': names, **groups}


def sgd_path_bounds(step_lengths):
    """Bounds on a vector sum with only the magnitudes of its addends known."""
    train.require(bool(step_lengths) and all(math.isfinite(v) and v >= 0 for v in step_lengths), 'invalid SGD length')
    length = math.fsum(step_lengths)
    return max(0., 2 * max(step_lengths) - length), length


def read_inner_steps(task, k, lr):
    steps = task['inner']
    train.require(len(steps) == k and task['support_minibatch_reused'] is True
                  and [step['index'] for step in steps] == list(range(k)), 'invalid archived inner steps')
    for row in steps:
        train.require(math.isfinite(row['support_gradient_norm']) and row['support_gradient_norm'] >= 0
                      and math.isfinite(row['clip_scale']) and 0 < row['clip_scale'] <= 1
                      and type(row['clipped']) is bool and row['clipped'] == (row['clip_scale'] < 1)
                      and math.isfinite(row['support_loss']) and row['support_loss'] >= 0, 'invalid support telemetry')
    lengths = [lr * row['support_gradient_norm'] * row['clip_scale'] for row in steps]
    return lengths, sum(row['clipped'] for row in steps), steps[0]['support_loss'], steps[-1]['support_loss']


def source_sgd_rows(cfg, evidence, adam_distances):
    lr = cfg['source_optimizer']['inner_lr']
    result = []
    for probe, seed in COHORTS:
        tasks = [task for task in cfg['source_tasks'] if task != probe]
        for arm, k in [(K1, 1), (K5, 5)]:
            identity = probe, seed, arm
            history = evidence['sources'][identity]['history']
            train.require(len(history) == 200 and adam_distances[identity] > 0, 'source history/target displacement differs')
            for update, rec in enumerate(history, start=1):
                rows = rec['telemetry']['tasks']
                train.require(rec['arm'] == arm and rec['disposable_policy_sgd_updates'] == 4*k
                              and [r['task_id'] for r in rows] == tasks, 'source task scope or K differs')
                for task in rows:
                    lengths, clipped, loss_first, loss_last = read_inner_steps(task, k, lr)
                    lower, upper = sgd_path_bounds(lengths)
                    result.append(dict(probe=probe, seed=seed, arm=arm, source_task=task['task_id'],
                        source_outer_update=update, source_base_outer_updates=update-1, inner_steps=k,
                        step_lengths_json=json.dumps(lengths), clipped_steps=clipped,
                        nominal_path_l2=upper, nominal_net_lower_l2=lower, nominal_net_upper_l2=upper,
                        actual_fp32_net_l2=None, matched_target_adam500_delta_l2=adam_distances[identity],
                        nominal_upper_over_adam500=upper/adam_distances[identity],
                        support_loss_before_step1=loss_first, support_loss_before_last_sgd_step=loss_last))
    train.require(len(result) == 9600 and sum(row['inner_steps'] for row in result) == 28800, 'source SGD coverage differs')
    return result


def describe(values):
    values = list(values)
    return dict(n=len(values), minimum=min(values), median=statistics.median(values), maximum=max(values))


def describe_sgd(rows):
    return dict(paths=len(rows), clipped_steps=sum(r['clipped_steps'] for r in rows),
                sgd_steps=sum(r['inner_steps'] for r in rows),
                **{field: describe(r[field] for r in rows) for field in ['nominal_net_lower_l2', 'nominal_net_upper_l2',
                    'nominal_upper_over_adam500', 'support_loss_before_step1', 'support_loss_before_last_sgd_step']})


def endpoint_rows(cfg, evidence, gate):
    group_metrics, cross_metrics, models = [], [], []
    fixed_by_seed = {}
    for probe, seed in COHORTS:
        before, after = {}, {}
        for arm in train.ARMS:
            identity = probe, seed, arm
            target, names = read_endpoint(cfg, evidence, gate, 'target', identity)
            if arm == A and seed not in fixed_by_seed:
                fixed_by_seed[seed] = make_fixed_initial(cfg['policy'], seed, target, names)
            fixed = fixed_by_seed[seed]
            row = evidence['targets'][identity]
            shared = evidence['cohorts'][probe, seed]
            train.require(len(set(shared['hashes'].values())) == 1
                          and train.tensor_hash({'template.' + n: v for n, v in fixed.items()}) == shared['hashes'][arm],
                          'fixed seeded state does not match audited source initialization')
            if arm == A:
                initial, source_pin, stage = fixed, None, 'fixed_seed_init'
            else:
                initial, source_names = read_endpoint(cfg, evidence, gate, 'source', identity)
                source = evidence['sources'][identity]
                train.require(source_names == names and source['initial_hash'] == shared['hashes'][arm], 'source route or paired seed differs')
                source_pin, stage = source['checkpoint'], 'source_last200'
            train.require(row['source_checkpoint'] == source_pin and row['initializer_device'] == 'cpu'
                          and row['source_policy_hash'] == row['initial_hash'] == train.tensor_hash(initial), 'target start is not the exact audited initial state')
            train.require(sum(initial[n].numel() for n in names) == 1499144
                          and initial.keys() == target.keys() == fixed.keys(), 'policy tensor capacity differs')
            train.require(all(torch.equal(state['fusion.0.weight'][:, -3:], fixed['fusion.0.weight'][:, -3:])
                              for state in [initial, target]), 'zero XYZ columns differ')
            train.require(train.tensor_hash({n: v for n, v in fixed.items() if n not in names}) == row['frozen']
                          and train.tensor_hash({n: v for n, v in initial.items() if n not in names}) == row['frozen'], 'frozen state differs at initialization')
            groups = groups_for(names)
            group_info = dict(probe=probe, seed=seed, arm=arm, before_stage=stage)
            for group, members in {**groups, **{'tensor:' + n: [n] for n in names}}.items():
                source_shift = tensor_comparison(fixed, initial, members)
                target_shift = tensor_comparison(initial, target, members)
                group_metrics.append(dict(**group_info, group=group, **target_shift,
                    seed_init_l2=source_shift['before_l2'], seed_to_before_delta_l2=source_shift['delta_l2'],
                    seed_to_before_delta_over_init=source_shift['delta_over_before'],
                    seed_to_before_cosine=source_shift['cosine']))
                if group == 'all_trainable':
                    losses = row['losses']
                    train.require(len(losses) == 500 and all(math.isfinite(v) and v >= 0 for v in losses), 'target loss ledger differs')
                    models.append(dict(**group_info, successes=evidence['outcomes'][identity]['successes'], episodes=20,
                        adam500_delta_l2=target_shift['delta_l2'], source_outer200_delta_l2=source_shift['delta_l2'],
                        target_online_loss_first20=statistics.fmean(losses[:20]), target_online_loss_last20=statistics.fmean(losses[-20:]),
                        target_initial_sha256=row['initial_hash'], last500=evidence['targets'][identity]['checkpoint']['sha256']))
            before[arm], after[arm] = ({n: initial[n] for n in names}, {n: target[n] for n in names})
        # Same seed/probe cross-arm comparisons supplement each arm's within-model change.
        for reference, candidate in [(A, K1), (A, K5), (A, C), (C, K1), (C, K5), (K1, K5)]:
            for stage, states in [('pre_adaptation', before), ('post_adaptation', after)]:
                for group, members in groups.items():
                    cross_metrics.append(dict(probe=probe, seed=seed, reference_arm=reference, comparison_arm=candidate,
                        stage=stage, group=group, **tensor_comparison(states[reference], states[candidate], members)))
    return models, group_metrics, cross_metrics


def write_csv(path, rows):
    with path.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        handle.flush()
        os.fsync(handle.fileno())


def analyze(output):
    started = time.perf_counter()
    output = Path(output).absolute()
    train.require(output.resolve() == output and output.parent == ROOT/'results'
                  and os.path.ismount('/data') and os.access(output.parent, os.W_OK) and not output.exists(),
                  'analysis requires a new directory under persistent project results')
    train.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and all(os.environ.get(k) == '1'
                  for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']), 'CPU single-thread environment required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float32)
    train.require(not torch.cuda.is_available(), 'CUDA must be hidden')
    gate = PayloadGate()
    with gate.installed(), readonly_compute():
        cfg, evidence = load_provenance()
        for name in ['torch', 'torchvision', 'numpy']:
            train.require(importlib.metadata.version(name) == cfg['versions'][name], 'endpoint reconstruction runtime differs: ' + name)
        models, metrics, cross = endpoint_rows(cfg, evidence, gate)
        sgd = source_sgd_rows(cfg, evidence, {key(row): row['adam500_delta_l2'] for row in models})
    reads = Counter((row['path'], row['operation']) for row in gate.events)
    train.require(reads == Counter({(path, op): 1 for path in evidence['declarations'] for op in ['hash', 'load']})
                  and not gate.denials, 'only the 42 original checkpoint SHA/load pairs are admitted')
    summaries = {}
    for arm in train.ARMS:
        summaries[arm] = {}
        for group in BLOCKS:
            rows = [r for r in metrics if r['arm'] == arm and r['group'] == group]
            summaries[arm][group] = {field: describe(r[field] for r in rows) for field in (
                'before_l2', 'after_l2', 'cosine', 'delta_l2', 'delta_rms', 'delta_over_before',
                'norm_ratio', 'seed_to_before_delta_l2', 'seed_to_before_cosine', 'seed_to_before_delta_over_init')}
    sgd_stats = {}
    for arm in [K1, K5]:
        all_rows = [r for r in sgd if r['arm'] == arm]
        sgd_stats[arm] = {name: describe_sgd([r for r in all_rows if r['source_outer_update'] >= first])
                          for name, first in [('all200', 1), ('last20', 181), ('update200', 200)]}
    output.mkdir(exist_ok=False)
    tables = dict(models=models, parameter_groups=metrics, paired_parameters=cross, source_sgd_paths=sgd)
    files = {}
    for name, rows in tables.items():
        path = output / f'{name.replace("_", "-")}.csv'
        write_csv(path, rows)
        files[name] = train.pin(path)
    report = dict(status='completed_readonly_inner_horizon_parameter_diagnostic', source_references=evidence['references'],
        script=train.pin(Path(__file__)), files=files, model_rows=models, layer_summaries=summaries, source_sgd_summaries=sgd_stats,
        source_sgd_exact_net_l2=None,
        source_sgd_measurement='archived clipped gradient magnitudes give nominal per-step lengths and triangle bounds, subject to original FP32 rounding',
        source_origin='one current outer state per source task and update; update 200 starts at outer199, not last200',
        target_origin='audited source last200 policy; A uses reconstructed hash-verified seeded initialization',
        checkpoint_count=42, source_endpoints=18, target_endpoints=24, reconstructed_A_seed_models=3,
        checkpoint_accesses=gate.events, device='cpu', torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
        model_forwards=0, gradients=0, optimizer_updates=0, native_steps=0, HDF5_reads=0, public_weight_archive_reads=0,
        initial_bank_reads=0, rollout_archive_reads=0, sealed_role_reads=0, elapsed_seconds=time.perf_counter()-started)
    train.durable_json(output/'analysis.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = analyze(args.output)
    print(json.dumps({k: result[k] for k in ['status', 'checkpoint_count', 'elapsed_seconds', 'files']}))


if __name__ == '__main__':
    main()
