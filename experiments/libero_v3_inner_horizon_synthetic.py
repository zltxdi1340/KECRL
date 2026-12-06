"""Invented scalar full-budget execution and independent analytic CPU audit.

Not a research runner. No HDF5, cached research features, weights, initial
states, environment, or training-result payloads may be read here.
"""
from __future__ import annotations

import argparse
import builtins
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from experiments import libero_v3_inner_horizon_protocol as p
from experiments.libero_formal_execution import Ledger
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as algorithm
from src.algorithms import libero_bc_fomaml_v3 as target_algorithm
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask


class ScalarPolicy(nn.Module):
    def __init__(self, value=.1):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(value, dtype=torch.float64))
        self.frozen = nn.Parameter(torch.tensor(.7, dtype=torch.float64), requires_grad=False)
        self.register_buffer('running_mean', torch.zeros(1, dtype=torch.float64))

    def forward_feature_sequence(self, agent, wrist, joint, gripper):
        return self.weight.expand(*joint.shape[:2], 7), None


def scalar_validate(policy):
    if (not isinstance(policy, ScalarPolicy) or policy.frozen.requires_grad
            or policy.frozen.grad is not None or float(policy.frozen) != .7
            or not torch.equal(policy.running_mean, torch.zeros_like(policy.running_mean))):
        raise ValueError('invented scalar profile/frozen state changed')
    route = tuple((name, value) for name, value in policy.named_parameters() if value.requires_grad)
    if tuple(name for name, _ in route) != ('weight',):
        raise ValueError('invented one-coordinate route changed')
    return route


class ScalarGenerator(nn.Module):
    def __init__(self, arm, value=.1):
        super().__init__()
        self.arm = algorithm.BASE_ARMS[arm]
        self.template = ScalarPolicy(value)

    def generator_route(self):
        scalar_validate(self.template)
        return tuple((name, value) for name, value in self.named_parameters() if value.requires_grad)

    def validate_spi(self, spi):
        task = spi.parameter_binding['task_id']
        if type(task) is not int or task not in p.SOURCES:
            raise PermissionError('invented source SPI only')
        return task

    def instantiate(self, spi):
        self.validate_spi(spi)
        return SimpleNamespace(policy=deepcopy(self.template))


def scalar_batch(label):
    mask = torch.ones(8, 10, dtype=torch.bool)
    mask[-1, -1] = False
    return dict(
        agentview_features=torch.zeros(8, 10, 1, dtype=torch.float64),
        eye_in_hand_features=torch.zeros(8, 10, 1, dtype=torch.float64),
        joint_states=torch.zeros(8, 10, 7, dtype=torch.float64),
        gripper_states=torch.zeros(8, 10, 2, dtype=torch.float64),
        actions=torch.full((8, 10, 7), label, dtype=torch.float64), valid_mask=mask)


def initial_value(seed):
    return .05 + (seed % 11 - 5) * .01


def window_sizes(probe):
    return {f'{task}:{role}': (31 if role == 'meta_support' else 23) + task
            for task in p.SOURCES if task != probe for role in ('meta_support', 'meta_query')}


def label_for(indices, task, *, query=False):
    return ((sum(indices) + task * 3 + (11 if query else 0)) % 17 - 8) / 10


def tasks_for(probe, indices):
    return tuple(LiberoBCMetaTask(
        SimpleNamespace(parameter_binding={'task_id':task}),
        scalar_batch(label_for(indices[f'{task}:meta_support'], task)),
        scalar_batch(label_for(indices[f'{task}:meta_query'], task, query=True)))
        for task in p.SOURCES if task != probe)


def snapshot(policy, optimizer):
    scalar_validate(policy)
    state = optimizer.state[policy.weight]
    return dict(weight=float(policy.weight.detach()), frozen=float(policy.frozen),
                running_mean=policy.running_mean.tolist(),
                optimizer=dict(step=int(state['step']), exp_avg=float(state['exp_avg']),
                               exp_avg_sq=float(state['exp_avg_sq'])))


@contextmanager
def zero_payload_guard():
    """Research access contract, not an OS security sandbox."""
    protected = [p.ROOT / name for name in ('results', 'checkpoints', 'datasets', 'third_party')]
    suffixes = {'.pt', '.pth', '.h5', '.hdf5', '.npz', '.npy', '.safetensors', '.pruned_init'}
    def protect(opener):
        def call(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                value = Path(os.fsdecode(path)).resolve()
                if value.suffix.lower() in suffixes or any(value.is_relative_to(x) for x in protected):
                    raise PermissionError('research payload reads/writes and SHA forbidden in synthetic flow')
            return opener(path, *args, **kwargs)
        return call
    def denied(*_args, **_kwargs):
        raise PermissionError('weights/downloads forbidden in synthetic flow')
    with patch.object(builtins, 'open', protect(builtins.open)), patch.object(io, 'open', protect(io.open)), \
            patch.object(torch, 'load', denied), patch.object(torch.hub, 'load_state_dict_from_url', denied):
        yield


def write_new(path, value):
    path = Path(path)
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, allow_nan=False, separators=(',', ':'))
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())


def scalar_caps():
    return dict(source_outer_optimizer_updates=3600, source_data_gradient_calls=48000,
                disposable_source_sgd_updates=28800, identity_pullback_vectors=14400,
                target_adaptation_updates=12000, source_forwards=48000, target_forwards=12000,
                target_backward_calls=12000, mock_episodes=480, mock_native_budget_charges=146400)


@contextmanager
def observed_operations(ledger, phase):
    grad, adam = torch.autograd.grad, torch.optim.Adam.step
    forward, add, backward = ScalarPolicy.forward_feature_sequence, torch.Tensor.add_, torch.Tensor.backward
    instantiate = ScalarGenerator.instantiate
    def counted_gradient(loss, route, **kwargs):
        if (phase['stage'] != 'source' or kwargs.get('create_graph') is not False
                or kwargs.get('allow_unused') is not False or any(not x.requires_grad for x in route)):
            raise ValueError('only trainable-only first-order source data gradients')
        return ledger.call('source_data_gradient_calls', grad, loss, route, **kwargs)
    def counted_adam(optimizer, *args, **kwargs):
        key = 'source_outer_optimizer_updates' if phase['stage'] == 'source' else 'target_adaptation_updates'
        return ledger.call(key, adam, optimizer, *args, **kwargs)
    def counted_forward(policy, *args, **kwargs):
        return ledger.call(phase['stage'] + '_forwards', forward, policy, *args, **kwargs)
    def counted_add(tensor, *args, **kwargs):
        if phase['stage'] == 'source' and isinstance(tensor, nn.Parameter):
            return ledger.call('disposable_source_sgd_updates', add, tensor, *args, **kwargs)
        return add(tensor, *args, **kwargs)
    def counted_backward(tensor, *args, **kwargs):
        if phase['stage'] != 'target':
            raise ValueError('source must use detached autograd.grad')
        return ledger.call('target_backward_calls', backward, tensor, *args, **kwargs)
    def counted_instantiate(generator, spi):
        if phase['stage'] == 'source':
            return ledger.call('identity_pullback_vectors', instantiate, generator, spi)
        value = instantiate(generator, spi)
        phase['target_initial'] = float(value.policy.weight.detach())
        return value
    with patch.object(torch.autograd, 'grad', counted_gradient), \
            patch.object(torch.optim.Adam, 'step', counted_adam), \
            patch.object(ScalarPolicy, 'forward_feature_sequence', counted_forward), \
            patch.object(torch.Tensor, 'add_', counted_add), \
            patch.object(torch.Tensor, 'backward', counted_backward), \
            patch.object(ScalarGenerator, 'instantiate', counted_instantiate):
        yield


def run_flow(output):
    output = Path(output).resolve()
    if not (output.is_relative_to(p.ROOT / 'logs') or output.is_relative_to(p.ROOT / 'tmp')):
        raise PermissionError('synthetic evidence belongs in logs or task temporary space')
    output.mkdir(parents=True, exist_ok=False)
    ledger, phase = Ledger(scalar_caps(), seconds=600), {'stage':'source'}
    sources, targets, trace = [], [], []
    with zero_payload_guard(), patch.object(algorithm, 'validate_policy', scalar_validate), \
            patch.object(target_algorithm, 'validate_policy', scalar_validate), \
            observed_operations(ledger, phase):
        for probe in p.PROBES:
            gate = p.SourcePartitionGate(probe)
            cohorts = {seed:{arm:ScalarGenerator(arm, initial_value(seed)) for arm in p.ARMS}
                       for seed in p.SEEDS}
            phase['stage'] = 'source'
            for seed in p.SEEDS:
                plan = p.schedule(seed, probe, window_sizes(probe), source=True)
                for arm in p.ARMS[1:]:
                    generator = cohorts[seed][arm]
                    learner = algorithm.InnerHorizonLearner(generator, arm=arm, probe_task=probe)
                    for update, indices in enumerate(plan):
                        before = float(generator.template.weight.detach())
                        receipt = learner.step(tasks_for(probe, indices), arm)
                        trace.append(dict(probe=probe, seed=seed, arm=arm, update=update,
                                          before=before, after=float(generator.template.weight.detach()),
                                          receipt=receipt))
                    gate.source_complete(seed, arm, learner.completed_updates)
                    sources.append(dict(probe=probe, seed=seed, arm=arm,
                                        **snapshot(generator.template, learner.optimizer)))
            gate.plan_admits(probe, 'meta_support', 'probe_adaptation', 0)
            phase['stage'] = 'target'
            for seed in p.SEEDS:
                plan = p.schedule(seed, probe, {'support':29 + probe}, source=False)
                for arm in p.ARMS:
                    generator = cohorts[seed][arm]
                    before = float(generator.template.weight.detach())
                    result = algorithm.adapt500(
                        generator, SimpleNamespace(parameter_binding={'task_id':probe}),
                        lambda update: scalar_batch(label_for(plan[update]['support'], probe)))
                    gate.target_complete(seed, arm, result.updates)
                    if float(generator.template.weight.detach()) != before or phase['target_initial'] != before:
                        raise ValueError('target adaptation modified its source initialization')
                    targets.append(dict(
                        probe=probe, seed=seed, arm=arm, initial=phase['target_initial'],
                        losses=list(result.losses), **snapshot(result.policy, result.optimizer)))
            for job in p.episodes():
                if job['probe_task'] == probe:
                    gate.plan_admits(probe, 'source_initial_0_19', 'closed_loop', job['initial_state_index'])
                    ledger.call('mock_episodes', lambda: None)
                    ledger.begin('mock_native_budget_charges', 305)
                    ledger.finish('mock_native_budget_charges', 305)
        for count in ledger.counts.values():
            if count['attempted'] != count['completed']:
                raise ValueError('unfinished synthetic operation')
        outcomes = [dict(job, success=False) for job in p.episodes()]
        decision = p.decision(outcomes)
        if decision['passed'] or decision['validation_authorized']:
            raise ValueError('invented failures must not unlock validation')
        record = dict(
            status='complete_invented_scalar_horizon_flow_pending_audit', formal_result=False,
            primary_pid=os.getpid(), parameters_executed=1,
            parameters_research_plan=p.POLICY_PARAMETERS, real_policy_updates=0,
            research_payload_reads=0, research_payload_SHA=0, real_native_steps=0,
            source= sources, target=targets, source_trace=trace,
            ledger=ledger.snapshot(), outcomes=outcomes, decision=decision)
        write_new(output / 'synthetic-primary.json', record)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    subprocess.run([sys.executable, '-m', 'experiments.libero_v3_inner_horizon_synthetic', '--audit',
                    str(output / 'synthetic-primary.json')], cwd=p.ROOT, env=env, check=True)
    audit = json.loads((output / 'synthetic-audit.json').read_text())
    if audit['primary_pid'] == audit['audit_pid'] or audit['status'] != 'passed_independent_scalar_horizon_audit':
        raise ValueError('fresh-process independent synthetic audit required')
    completion = dict(status='complete_independently_audited_invented_horizon_flow',
                      formal_result=False, primary=str(output / 'synthetic-primary.json'),
                      audit=str(output / 'synthetic-audit.json'), checks=audit['checks'],
                      ledger=record['ledger'], research_payload_reads=0,
                      research_payload_SHA=0, real_native_steps=0, real_policy_updates=0)
    write_new(output / 'synthetic-completion.json', completion)
    return completion


def analytic_audit(record):
    """Independent Python scalar MSE, clipped SGD and Adam; no Torch evaluations."""
    checks = 0
    def equal(actual, expected):
        nonlocal checks
        checks += 1
        if not math.isfinite(actual) or abs(actual - expected) > 2e-12:
            raise ValueError(f'analytic scalar audit mismatch: {actual} versus {expected}')
    def clip(gradient):
        return min(1. / (abs(gradient) + 1e-6), 1.)
    def adam(theta, m, v, gradient, step):
        m = .9 * m + (1 - .9) * gradient
        v = .999 * v + (1 - .999) * gradient ** 2
        theta -= (.0003 / (1 - .9 ** step)) * m / (math.sqrt(v) / math.sqrt(1 - .999 ** step) + 1e-8)
        return theta, m, v
    def endpoint(row, theta, m, v, steps):
        equal(row['weight'], theta); equal(row['frozen'], .7)
        equal(row['optimizer']['exp_avg'], m); equal(row['optimizer']['exp_avg_sq'], v)
        if row['optimizer']['step'] != steps or row['running_mean'] != [0.]:
            raise ValueError('endpoint step or frozen buffer changed')
    if (record['formal_result'] or record['parameters_executed'] != 1
            or any(record[k] != 0 for k in ('research_payload_reads', 'research_payload_SHA',
                                           'real_native_steps', 'real_policy_updates'))):
        raise ValueError('invented zero-research scope changed')
    if record['ledger']['caps'] != scalar_caps():
        raise ValueError('synthetic caps changed')
    for key, cap in scalar_caps().items():
        if record['ledger']['counts'][key] != dict(attempted=cap, completed=cap):
            raise ValueError('actual operation envelope mismatch')
    if (len(record['source']) != 18 or len(record['target']) != 24
            or len(record['source_trace']) != 3600):
        raise ValueError('complete synthetic model and source-update envelope required')
    source_ends, trace_index, source_index = {}, 0, 0
    for probe in p.PROBES:
        for seed in p.SEEDS:
            plan = p.schedule(seed, probe, window_sizes(probe), source=True)
            for arm in p.ARMS[1:]:
                theta, m, v = initial_value(seed), 0., 0.
                inner_steps = {p.B1: 1, p.B5: 5, p.C: 0}[arm]
                for update, indices in enumerate(plan):
                    row = record['source_trace'][trace_index]; trace_index += 1
                    if (row['probe'], row['seed'], row['arm'], row['update']) != (probe, seed, arm, update):
                        raise ValueError('source trace identity/order changed')
                    equal(row['before'], theta)
                    receipt, gradients, norms = row['receipt'], [], []
                    expected = dict(data_gradient_calls=4 * (max(1, inner_steps) + 1),
                                    generator_vjp_calls=0, identity_pullbacks=4,
                                    disposable_policy_sgd_updates=4 * inner_steps,
                                    generator_optimizer_updates=1, source_spi_count=4, arm=arm)
                    if (any(receipt.get(k) != v for k, v in expected.items())
                            or len(receipt['telemetry']['tasks']) != 4):
                        raise ValueError('source update receipt differs from analytic work')
                    for task, stats in zip([t for t in p.SOURCES if t != probe],
                                           receipt['telemetry']['tasks']):
                        if stats['task_id'] != task or len(stats['inner']) != max(1, inner_steps):
                            raise ValueError('inner trace identity/length changed')
                        support = label_for(indices[f'{task}:meta_support'], task)
                        query = label_for(indices[f'{task}:meta_query'], task, query=True)
                        adapted = theta
                        for inner in stats['inner']:
                            g = 2 * (adapted - support)
                            equal(inner['support_loss'], (adapted - support) ** 2)
                            equal(inner['support_gradient_norm'], abs(g))
                            if inner_steps:
                                equal(inner['clip_scale'], clip(g))
                                adapted -= .001 * g * clip(g)
                            elif inner['clip_scale'] is not None:
                                raise ValueError('C must not perform inner SGD')
                        qg = 2 * (adapted - query)
                        gradient = qg if inner_steps else (2 * (theta - support) + qg) / 2
                        equal(stats['query_loss'], (adapted - query) ** 2)
                        equal(stats['query_gradient_norm'], abs(qg))
                        equal(stats['task_gradient_norm'], abs(gradient))
                        gradients.append(gradient); norms.append(abs(gradient))
                    mean = sum(gradients) / 4
                    equal(receipt['outer_gradient_norm'], abs(mean))
                    equal(receipt['telemetry']['outer_clip_scale'], clip(mean))
                    # Compare variances; taking sqrt near zero amplifies ULP noise.
                    equal(receipt['telemetry']['task_gradient_rms_dispersion'] ** 2,
                          max(0., sum(x*x for x in norms)/4 - mean*mean))
                    theta, m, v = adam(theta, m, v, mean * clip(mean), update + 1)
                    equal(row['after'], theta)
                end = record['source'][source_index]; source_index += 1
                if (end['probe'], end['seed'], end['arm']) != (probe, seed, arm):
                    raise ValueError('source endpoint identity/order changed')
                endpoint(end, theta, m, v, 200)
                source_ends[probe, seed, arm] = theta
    target_index = 0
    for probe in p.PROBES:
        for seed in p.SEEDS:
            plan = p.schedule(seed, probe, {'support':29 + probe}, source=False)
            for arm in p.ARMS:
                row = record['target'][target_index]; target_index += 1
                if (row['probe'], row['seed'], row['arm']) != (probe, seed, arm) or len(row['losses']) != 500:
                    raise ValueError('target endpoint identity/loss trace changed')
                theta = initial_value(seed) if arm == p.A else source_ends[probe, seed, arm]
                equal(row['initial'], theta)
                m, v = 0., 0.
                for update, indices in enumerate(plan):
                    label = label_for(indices['support'], probe)
                    equal(row['losses'][update], (theta - label) ** 2)
                    gradient = 2 * (theta - label)
                    theta, m, v = adam(theta, m, v, gradient * clip(gradient), update + 1)
                endpoint(row, theta, m, v, 500)
    outcomes = record['outcomes']
    if (len(outcomes) != 480 or any(row['success'] is not False for row in outcomes)
            or record['decision'] != p.decision(outcomes) or record['decision']['passed']):
        raise ValueError('failed mock episodes or continuation rejection changed')
    return dict(status='passed_independent_scalar_horizon_audit', checks=checks,
                audit_pid=os.getpid(), primary_pid=record['primary_pid'],
                checked_source_updates=3600, checked_target_losses=12000,
                model_forwards=0, autograd_calls=0, optimizer_steps=0,
                research_payload_reads=0, research_payload_SHA=0, real_native_steps=0,
                analytic_tolerance=2e-12)


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--output', type=Path)
    group.add_argument('--audit', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.audit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise PermissionError('independent audit must hide CUDA')
        with zero_payload_guard():
            record = json.loads(args.audit.read_text())
            result = analytic_audit(record)
            result['primary_sha256'] = hashlib.sha256(args.audit.read_bytes()).hexdigest()
            write_new(args.audit.parent / 'synthetic-audit.json', result)
    else:
        result = run_flow(args.output)
    print(json.dumps(result if args.audit else {
        k:v for k,v in result.items() if k != 'ledger'}, sort_keys=True))


if __name__ == '__main__':
    main()
