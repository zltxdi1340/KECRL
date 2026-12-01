"""Bound source training v2; probe query is never admitted or read."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import torch

from experiments import libero_v3_source_abc_training_v2 as e
from experiments import run_libero_v3_source_abc as previous
from src.algorithms import libero_bc_fomaml_v3 as learning

real_profile, schedule, batch = previous.real_profile, previous.schedule, previous.batch
checkpoint_value = previous.checkpoint_value


class FeatureCache(previous.FeatureCache):
    def __init__(self, *args, probe, **kwargs):
        super().__init__(*args, **kwargs); self.probe = probe

    def build(self, task, role):
        e.require(not (task == self.probe and role == 'meta_query'), 'probe query forbidden before any SHA/open')
        return super().build(task, role)


def train_core(cfg, inputs, profile, public, *, gate, ledger, device, cache_factory=FeatureCache):
    """Complete600/4800/2400/9000 flow; caller owns binding/runtime/payload gate."""
    output = Path(cfg['output']) / 'train'; output.mkdir(parents=True, exist_ok=False)
    checkpoints = Path(cfg['checkpoints']); e.require(not checkpoints.exists(), 'new checkpoint directory required')
    checkpoints.mkdir(parents=True)
    monitor = e.ComputeMonitor(ledger, profile); monitor.target_device = device
    evidence = dict(status=e.TRAIN_STATUS, probe_query_allowed=False, profile=profile['name'],
        policy_parameters=profile['policy_parameters'], generator_parameters=profile['generator_parameters'],
        folds=[], sources=[], targets=[], events=[], payload_events=gate.events, no_automatic_retry=True)
    try:
        with monitor.installed():
            for fold in cfg['folds']:
                probe = fold['probe']; access = e.FoldAccess(probe, evidence['events'])
                # A blank/public encoder is created once per fold but shares the
                # same admitted public state. No source readout is run here.
                encoder_policy = ledger.call('cache_models', profile['blank_policy'], e.SEEDS[0], public).to(device)
                initial_frozen = monitor.check_frozen(encoder_policy)
                loader = cache_factory(cfg, inputs, encoder_policy.visual_encoder, gate, ledger, probe=probe)
                caches, records = {}, {}
                def cache(task, role):
                    access.admit(task, role)
                    arrays, rec = loader.build(task, role); caches[(task, role)] = arrays; records[(task, role)] = rec
                for task in fold['source_update_tasks']:
                    for role in ['meta_support', 'meta_query']:cache(task, role)
                e.require(monitor.check_frozen(encoder_policy) == initial_frozen, 'cache encoding changed backbone')
                del encoder_policy
                cohorts = {}
                for seed in e.SEEDS:
                    ledger.begin('generator_instances', 3)
                    generators = profile['factory'](seed, public)
                    ledger.finish('generator_instances', 3)
                    e.require(len({e.tensor_hash(g.state_dict()) for g in generators.values()}) == 1, 'ABC initial weights differ')
                    cohorts[seed] = generators
                    source_plan = schedule(seed, probe, {f'{t}:{r}': len(caches[(t, r)]['actions'])
                        for t in fold['source_update_tasks'] for r in ['meta_support', 'meta_query']}, source=True)
                    for arm in e.ARMS:
                        generator = generators[arm].to(device)
                        monitor.hook_generator(generator)
                        if arm == e.ARMS[0]:continue
                        initial = e.tensor_hash(generator.state_dict()); frozen = monitor.check_frozen(generator.template)
                        learner = learning.LiberoBCFirstOrderLearnerV3(generator, probe_task=probe)
                        history = []
                        for update, plan in enumerate(source_plan):
                            tasks = [learning.LiberoBCMetaTask(profile['spis'][t],
                                batch(caches[(t, 'meta_support')], plan[f'{t}:meta_support'], device),
                                batch(caches[(t, 'meta_query')], plan[f'{t}:meta_query'], device)) for t in fold['source_update_tasks']]
                            before = monitor.check_frozen(generator.template)
                            with monitor.scope('source', probe=probe, seed=seed, arm=arm, update=update):
                                monitor.optimizer_ids = tuple(id(p) for _, p in generator.generator_route())
                                item = learner.step(tasks, arm)
                            e.require(monitor.check_frozen(generator.template) == before == frozen, 'outer frozen state changed')
                            history.append(item)
                        identity = dict(probe=probe, seed=seed, arm=arm)
                        cp = e.save_checkpoint(checkpoints / f'source-{probe}-{seed}-{arm}-last50.pt',
                            checkpoint_value(generator, learner.optimizer, identity=identity, updates=50,
                                names=[n for n, _ in learner.route], initial_hash=initial, initial_frozen=frozen), gate, ledger, 'source_checkpoints')
                        evidence['sources'].append(dict(**identity, checkpoint=cp, initial_hash=initial, frozen=frozen,
                            batch_plan=source_plan, batch_hash=e.json_hash(source_plan), updates=learner.completed_updates, history=history))
                        access.source_complete(seed, arm, learner.completed_updates)
                # Even probe hashing is delayed until every B/C source50 is done.
                cache(probe, 'meta_support')
                # Canonical CPU G_omega(z) prevents CPU audit versus CUDA GEMV
                # reduction order from introducing an initialization hash ULP.
                for generators in cohorts.values():
                    for generator in generators.values():generator.to('cpu')
                for seed in e.SEEDS:
                    target_plan = schedule(seed, probe, {'support': len(caches[(probe, 'meta_support')]['actions'])}, source=False)
                    for arm in e.ARMS:
                        generator = cohorts[seed][arm]; unchanged = e.tensor_hash(generator.state_dict())
                        with monitor.scope('target', probe=probe, seed=seed, arm=arm):
                            result = learning.adapt500(generator, profile['spis'][probe],
                                lambda step: batch(caches[(probe, 'meta_support')], target_plan[step]['support'], device))
                            initial = monitor.initial_policy_hash; frozen = monitor.initial_frozen_hash
                        e.require(monitor.check_frozen(result.policy) == frozen, 'target frozen state changed')
                        e.require(e.tensor_hash(generator.state_dict()) == unchanged, 'adaptation contaminated SPT')
                        identity = dict(probe=probe, seed=seed, arm=arm)
                        cp = e.save_checkpoint(checkpoints / f'target-{probe}-{seed}-{arm}-last500.pt',
                            checkpoint_value(result.policy, result.optimizer, identity=identity, updates=500,
                                names=[n for n, p in result.policy.named_parameters() if p.requires_grad], initial_hash=initial, initial_frozen=frozen), gate, ledger, 'target_checkpoints')
                        row = dict(**identity, checkpoint=cp, initial_hash=initial, frozen=frozen, initializer_device='cpu', losses=list(result.losses),
                            batch_plan=target_plan, batch_hash=e.json_hash(target_plan), updates=result.updates)
                        evidence['targets'].append(row)
                        access.target_complete(seed, arm, result.updates)
                        del result
                evidence['folds'].append(dict(probe=probe, caches=loader.records, peak_cache_bytes=loader.bytes))
                del caches, records, loader, cohorts, generator, generators, learner, tasks
                monitor.last_policy = None
                gc.collect()
                if device.type == 'cuda':torch.cuda.empty_cache()
        evidence.update(ledger=ledger.snapshot(), autograd_trace=monitor.trace, payload_events=list(gate.events), denied_payloads=list(gate.denials))
        e.write_new(output / 'training.json', evidence)
        return evidence
    except BaseException as error:
        e.write_new(output / 'stopped.json', dict(status='stopped_no_retry', error=repr(error),
            ledger=ledger.snapshot(), events=evidence['events'], autograd_trace=monitor.trace, payload_events=gate.events))
        raise


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    cfg, _ = e.preflight(args.binding, 'train')
    device, gpu = e.runtime(cfg)
    ledger = e.BudgetLedger(cfg, 'train'); gate = e.PayloadGate()
    e.claim_stage(cfg, 'train', e.pin(args.binding))
    with gate.installed():
        inputs = e.base.declared_inputs(cfg); profile = real_profile(cfg)
        e.checked_pin(gate, ledger, 'public_sha', inputs['public_weights'])
        with gate.operation(inputs['public_weights']['path'], 'load'):
            public = ledger.call('public_load', torch.load, inputs['public_weights']['path'], map_location='cpu', weights_only=True)
        result = train_core(cfg, inputs, profile, public, gate=gate, ledger=ledger, device=device)
    e.write_new(Path(cfg['output']) / 'train/process.json', dict(config=e.pin(e.CONFIG), binding=e.pin(args.binding),
        contract=e.pin(e.CONTRACT), GPU=gpu, pid=os.getpid(), ledger=result['ledger'],
        device=str(device), dtype='float32', deterministic=torch.are_deterministic_algorithms_enabled(),
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        matmul_TF32=torch.backends.cuda.matmul.allow_tf32, cudnn_TF32=torch.backends.cudnn.allow_tf32,
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'], targets=len(result['targets']))), flush=True)


if __name__ == '__main__':main()
