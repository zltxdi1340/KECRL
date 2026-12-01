"""Source ABC execution. Real CLI accepts only the fixed, bound v3 profile.

The injectable cores are also exercised with invented files and small networks;
there is no synthetic/shortened-budget option in the research entry point.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import gc
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_source_abc_execution as e
from src.algorithms import libero_bc_fomaml_v3 as learning
from src.skills.libero_pick_place_spt_v3 import (
    build_v3_spt, instantiate_v3_spi, make_v3_abc_generators, validate_policy,
)
from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3


def real_profile(cfg):
    family = json.loads((e.ROOT / 'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    settings = json.loads((e.ROOT / 'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record = build_v3_spt(family, settings)
    def factory(seed, public):
        return make_v3_abc_generators(record, cfg['policy'], seed=seed, public_state=public)
    def blank(seed, public):
        return make_visual_readout_policy_v3(cfg['policy'], arm='spatial_coordinates_zero_xyz', seed=seed, public_state=public)
    return dict(name='fixed_v3', policy_parameters=1499144, generator_parameters=1518933,
        factory=factory, blank_policy=blank, spis={t: instantiate_v3_spi(record, family, settings, t)[0] for t in e.science.SOURCES},
        validate=validate_policy)


def schedule(seed, probe, sizes, *, source):
    rng = torch.Generator().manual_seed(seed + probe * (100000 if source else 10000) + (1000003 if source else 777))
    keys = sorted(sizes, key=lambda k: (int(k.split(':')[0]), ['meta_support', 'meta_query'].index(k.split(':')[1]))) if source else sorted(sizes)
    return [{key: torch.randint(sizes[key], (8,), generator=rng).tolist() for key in keys}
        for _ in range(50 if source else 500)]


class FeatureCache:
    """One fold in RAM; only causal public HDF fields enter frozen encoding."""
    def __init__(self, cfg, inputs, encoder, gate, ledger, *, manifest=None, split=None):
        self.cfg, self.inputs, self.encoder, self.gate, self.ledger = cfg, inputs, encoder, gate, ledger
        self.manifest = manifest or json.loads((e.ROOT / 'configs/libero_spatial_dataset_manifest_v1.json').read_text())
        self.split = split or json.loads((e.ROOT / 'configs/libero_spatial_transfer_split_candidate_v1.json').read_text())
        self.verified = set(); self.bytes = 0; self.records = []

    def build(self, task, role):
        from src.environments.libero_causal_t1_dataset import CausalT1LiberoSequenceDataset
        item = self.inputs['sources'][str(task)]
        if task not in self.verified:
            e.checked_pin(self.gate, self.ledger, 'source_sha', item); self.verified.add(task)
        slices, expected = [], []; self.ledger.begin('window_cache')
        with self.gate.operation(item['path'], 'load'), e.hdf_guard(item['path'], role, self.ledger, slices, expected):
            ds = CausalT1LiberoSequenceDataset(self.split, self.manifest, Path(self.cfg['data_root']),
                task_id=task, demonstration_role=role, sequence_length=10, stride=10,
                access_phase='post_method_freeze', verify_sha256=False)
            try:
                count = len(ds)
                e.require(0 < count <= 1024, 'window cap exceeded before cache allocation')
                # The allocator sees the complete prospective fold footprint first.
                need = count * 10 * (2 * 512 * 4 * 4 * 4 + (7 + 2 + 7) * 4 + 1)
                e.require(self.bytes + need <= self.cfg['runtime']['feature_cache_limit_bytes'], 'fold cache byte cap')
                arrays = {k: torch.empty((count, 10, *shape), dtype=dtype) for k, shape, dtype in [
                    ('agentview_features', (512, 4, 4), torch.float32), ('eye_in_hand_features', (512, 4, 4), torch.float32),
                    ('joint_states', (7,), torch.float32), ('gripper_states', (2,), torch.float32),
                    ('actions', (7,), torch.float32), ('valid_mask', (), torch.bool)]}
                windows = [dict(demonstration_index=w.demonstration_index, start=w.start, valid_length=w.valid_length) for w in ds.windows]
                for w in windows:
                    for field in e.science.HDF5_FIELDS:
                        offset = 0 if field == 'actions' else -1
                        expected.append(dict(member=f"/data/demo_{w['demonstration_index']}/{field}",
                            start=w['start'] + offset, stop=w['start'] + w['valid_length'] + offset))
                # This reads only action dataset shape metadata, never t=0 values.
                lengths = {str(i): int(ds._open()['data'][f'demo_{i}']['actions'].shape[0]) for i in ds.access.demonstration_indices}
                for start in range(0, count, 8):
                    rows = [self.ledger.call('dataset_items', ds.__getitem__, i) for i in range(start, min(start + 8, count))]
                    end = start + len(rows)
                    for field in ['joint_states', 'gripper_states', 'actions', 'valid_mask']:
                        arrays[field][start:end] = torch.stack([r[field] for r in rows])
                    for image, field in [('agentview_rgb', 'agentview_features'), ('eye_in_hand_rgb', 'eye_in_hand_features')]:
                        rgb = torch.stack([r[image] for r in rows]).reshape(-1, 3, 128, 128).to(next(self.encoder.parameters()).device)
                        self.ledger.begin('cache_image_rows', len(rgb))
                        with torch.no_grad():value = self.ledger.call('cache_encoder', self.encoder.encode_frozen, rgb)
                        self.ledger.finish('cache_image_rows', len(rgb))
                        e.require(value.shape == (len(rgb), 512, 4, 4) and value.dtype == torch.float32
                            and not value.requires_grad and bool(torch.isfinite(value).all()), 'cache encoder schema')
                        arrays[field][start:end] = value.detach().cpu().reshape(end - start, 10, 512, 4, 4)
                actual = sum(t.numel() * t.element_size() for t in arrays.values())
                e.require(actual == need, 'cache byte accounting differs'); self.bytes += actual
                record = dict(task=task, role=role, source=item, windows=windows, demonstration_lengths=lengths,
                    slices=slices, array_hashes={k: e.tensor_hash({k: v}) for k, v in arrays.items()},
                    cache_hash=e.tensor_hash(arrays), payload_bytes=actual, access=ds.access_record)
                e.require(not expected, 'source slice schedule not exhausted')
                self.records.append(record)
            finally:ds.close()
        self.ledger.finish('window_cache')
        return arrays, record


def batch(cache, indices, device):
    return {k: v[indices].to(device) for k, v in cache.items()}


def checkpoint_value(model, optimizer, *, identity, updates, names, initial_hash, initial_frozen):
    return dict(identity=identity, updates=updates, state_dict=e.cpu_copy(model.state_dict()),
        optimizer=e.cpu_copy(optimizer.state_dict()), parameter_names=list(names),
        initial_hash=initial_hash, initial_frozen=initial_frozen,
        final_hash=e.tensor_hash(model.state_dict()))


def train_core(cfg, inputs, profile, public, *, gate, ledger, device, cache_factory=FeatureCache):
    """Complete600/4800/2400/9000 flow; caller owns binding/runtime/payload gate."""
    output = Path(cfg['output']) / 'train'; output.mkdir(parents=True, exist_ok=False)
    checkpoints = Path(cfg['checkpoints']); e.require(not checkpoints.exists(), 'new checkpoint directory required')
    checkpoints.mkdir(parents=True)
    monitor = e.ComputeMonitor(ledger, profile); monitor.target_device = device
    evidence = dict(status='complete_source_ABC_training_pending_independent_audit', profile=profile['name'],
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
                loader = cache_factory(cfg, inputs, encoder_policy.visual_encoder, gate, ledger)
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
                fitted = []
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
                        evidence['targets'].append(row); fitted.append((result.policy, row))
                        access.target_complete(seed, arm, result.updates)
                        del result
                cache(probe, 'meta_query')
                for model, row in fitted:
                    model.eval(); total = 0.; frames = 0
                    with monitor.scope('query', probe=probe, seed=row['seed'], arm=row['arm']), torch.no_grad():
                        query = caches[(probe, 'meta_query')]
                        for start in range(0, len(query['actions']), 8):
                            b = batch(query, list(range(start, min(start + 8, len(query['actions'])))), device)
                            n = int(b['valid_mask'].sum()); total += float(learning.bc_loss_v3(model, b)) * 7 * n; frames += n
                    row['query'] = dict(valid_frames=frames, loss=total / (7 * frames), selection=False)
                evidence['folds'].append(dict(probe=probe, caches=loader.records, peak_cache_bytes=loader.bytes))
                del caches, records, loader, cohorts, fitted, model, generator, learner
                gc.collect()
                if device.type == 'cuda':torch.cuda.empty_cache()
        evidence.update(ledger=ledger.snapshot(), autograd_trace=monitor.trace, payload_events=list(gate.events), denied_payloads=list(gate.denials))
        e.write_new(output / 'training.json', evidence)
        return evidence
    except BaseException as error:
        e.write_new(output / 'stopped.json', dict(status='stopped_no_retry', error=repr(error),
            ledger=ledger.snapshot(), events=evidence['events'], autograd_trace=monitor.trace, payload_events=gate.events))
        raise


@contextmanager
def evaluation_native_guard(adapter, ledger):
    native = adapter.environment; original = native.step
    state = dict(resetting=False, zeros=0, pending=None)
    def step(action):
        a = np.asarray(action)
        e.require(a.shape == (7,) and a.dtype == np.float32 and np.isfinite(a).all() and np.max(np.abs(a)) <= 1, 'native action schema')
        if state['resetting']:
            e.require(state['zeros'] < 5 and np.array_equal(a, np.zeros(7, np.float32)), 'only five reset zero actions')
            ledger.begin('stabilization_steps'); state['zeros'] += 1
        else:
            e.require(state['pending'] is not None and np.array_equal(a, state['pending']), 'native action without policy admission')
            state['pending'] = None
        result = ledger.call('native_steps', original, action)
        if state['resetting']:ledger.finish('stabilization_steps')
        return result
    native.step = step
    original_render = getattr(native, 'render', None)
    def deny(*_a, **_k):raise PermissionError('extra render forbidden')
    if original_render is not None:native.render = deny
    try:yield state
    finally:
        native.step = original
        if original_render is not None:native.render = original_render


def predict(model, observation, device, ledger):
    def guard(key, fn, *args, **kwargs):
        e.require(key in ['frozen_encoder', 'spatial_readout'], 'evaluation readout kind')
        e.require(args[0].shape[0] == 1, 'one public image per evaluation camera')
        return ledger.call(key, fn, *args, **kwargs)
    model.compute_guard = guard
    fields = [torch.from_numpy(np.ascontiguousarray(observation[k])).to(device) for k in e.SHAPES]
    fields[:2] = [a.permute(2, 0, 1) for a in fields[:2]]
    with torch.no_grad():
        action, context, count = ledger.call('policy_forward', model.forward_window_step, *(a.unsqueeze(0) for a in fields))
    e.require(context is None and count == 1 and action.shape == (1, 7) and action.dtype == torch.float32
        and torch.isfinite(action).all() and bool((action.abs() <= 1).all()), 'frame action contract')
    return action[0].cpu().numpy().copy()


def eval_core(*args, **kwargs):
    from experiments.libero_action_component_audit_execution import zero_update_guard
    with zero_update_guard():return _eval_core(*args, **kwargs)


def _eval_core(cfg, training, profile, public, *, gate, ledger, device, initial_loader, adapter_factory):
    output = Path(cfg['output']) / 'eval'; output.mkdir(parents=True, exist_ok=False)
    rows, receipts, banks, reset_refs = [], [], {}, {}
    targets = {(r['probe'], r['seed'], r['arm']): r for r in training['targets']}
    try:
        for probe in [0, 1]:
            ledger.begin('initial_reads'); ledger.begin('numeric_rows', 20)
            banks[probe], receipt = initial_loader(probe)
            e.require(len(banks[probe]) == 20 and receipt['numeric_rows_decoded'] == list(range(20)), 'exact source20 rows')
            ledger.finish('initial_reads'); ledger.finish('numeric_rows', 20); receipts.append(dict(probe=probe, **receipt))
        for probe in [0, 1]:
            for seed in e.SEEDS:
                for arm in e.ARMS:
                    item = targets[(probe, seed, arm)]['checkpoint']; e.checked_pin(gate, ledger, 'checkpoint_sha', item)
                    with gate.operation(item['path'], 'load'):cp = ledger.call('checkpoint_load', torch.load, item['path'], map_location='cpu', weights_only=True)
                    model = ledger.call('models', profile['blank_policy'], seed, public).to(device)
                    model.load_state_dict(cp['state_dict'], strict=True); model.eval(); profile['validate'](model)
                    before = ledger.call('weight_checks', e.tensor_hash, model.state_dict())
                    adapter = ledger.call('adapters', adapter_factory, probe, banks[probe])
                    try:
                        with evaluation_native_guard(adapter, ledger) as native:
                            for initial in range(20):
                                job = dict(probe_task=probe, seed=seed, arm=arm, initial_state_index=initial,
                                    episode_id=f'{probe}-{seed}-{arm}-{initial:02d}')
                                native.update(resetting=True, zeros=0)
                                obs, info = ledger.call('resets', adapter.reset, initial_state_index=initial)
                                native['resetting'] = False
                                e.require(native['zeros'] == 5 and info['step_count'] == 0 and not info['success'], 'reset bookkeeping')
                                summary = ledger.call('observations', e.observation_summary, obs)
                                key = (probe, seed, initial)
                                if key in reset_refs:e.require(reset_refs[key] == summary, 'ABC reset observation differs; zero tolerance')
                                else:reset_refs[key] = summary
                                observations = {k: [v.copy()] for k, v in obs.items()}; summaries = [summary]
                                actions, rewards, terms, truncs = [], [], [], []
                                for step in range(300):
                                    action = predict(model, obs, device, ledger)
                                    ledger.begin('policy_actions'); native['pending'] = action.copy()
                                    obs, reward, terminated, truncated, info = adapter.step(action)
                                    ledger.finish('policy_actions')
                                    e.require(native['pending'] is None and type(terminated) is bool and type(truncated) is bool
                                        and np.isfinite(reward) and info['step_count'] == step + 1
                                        and info['success'] is terminated and not (terminated and truncated), 'native endpoint agreement')
                                    summary = ledger.call('observations', e.observation_summary, obs)
                                    summaries.append(summary)
                                    for k in e.SHAPES:observations[k].append(obs[k].copy())
                                    actions.append(action); rewards.append(reward); terms.append(terminated); truncs.append(truncated)
                                    if terminated or truncated:break
                                e.require(terminated or (truncated and len(actions) == 300), 'episode incomplete')
                                archive = output / (job['episode_id'] + '.npz')
                                with gate.operation(archive, 'write'):
                                    np.savez_compressed(archive, **{k: np.stack(v) for k, v in observations.items()},
                                        actions=np.array(actions, np.float32), rewards=np.array(rewards, np.float64),
                                        terminated=np.array(terms, bool), truncated=np.array(truncs, bool))
                                with gate.operation(archive, 'hash'):archive_pin = e.pin(archive)
                                row = dict(**job, success=terminated, terminal_step=len(actions), reset=e.observation_summary({k: observations[k][0] for k in e.SHAPES}),
                                    terminal=summary, observation_sequence_sha256=e.json_hash(summaries),
                                    archive=archive_pin, checkpoint=item, reset_zero_steps=native['zeros'])
                                rows.append(row); e.bump(ledger, 'episodes')
                                with (output / 'episodes.jsonl').open('a') as handle:handle.write(json.dumps(row, sort_keys=True) + '\n')
                    finally:adapter.close()
                    e.require(ledger.call('weight_checks', e.tensor_hash, model.state_dict()) == before == cp['final_hash'], 'evaluation changed weights')
                    del model, cp
        result = dict(status='complete_source_ABC_360_pending_independent_audit', profile=profile['name'], rows=rows,
            initial_access=receipts, decision=e.science.decision(rows), ledger=ledger.snapshot(), payload_events=gate.events, no_automatic_retry=True)
        e.write_new(output / 'evaluation.json', result); return result
    except BaseException as error:
        e.write_new(output / 'stopped.json', dict(status='stopped_no_retry', error=repr(error), rows=rows,
            ledger=ledger.snapshot(), payload_events=gate.events)); raise


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--stage', choices=['train', 'eval'], required=True)
    args = parser.parse_args()
    cfg, bound = e.preflight(e.science.CONFIG, e.binding_path(args.stage), args.stage)
    device, gpu = e.runtime(cfg); ledger = e.BudgetLedger(cfg, args.stage); gate = e.PayloadGate()
    e.claim_stage(cfg, args.stage, e.pin(e.binding_path(args.stage)))
    with gate.installed():
        inputs = e.declared_inputs(cfg); profile = real_profile(cfg)
        if args.stage == 'train':
            e.checked_pin(gate, ledger, 'public_sha', inputs['public_weights'])
            with gate.operation(inputs['public_weights']['path'], 'load'):
                public = ledger.call('public_load', torch.load, inputs['public_weights']['path'], map_location='cpu', weights_only=True)
            result = train_core(cfg, inputs, profile, public, gate=gate, ledger=ledger, device=device)
        else:
            # Backbone weights come from the audited target checkpoints, not a
            # second public-weight read outside the closed-loop budget.
            training = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
            from src.environments.libero_initial_state_reader import load_initial_state_rows, inspect_initial_bank_header
            from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
            def initial_loader(task):
                item = inputs['initial_banks'][str(task)]
                with gate.operation(item['path'], 'load'):
                    header = inspect_initial_bank_header(item['path'], item)
                    item = {**item, 'pickle_header_sha256': header['pickle_header_sha256']}
                    return load_initial_state_rows(item['path'], item, list(range(20)), authorized_indices=list(range(20)))
            def adapter(task, states):
                return _build_injected_adapter(suite_name='libero_spatial', task_id=task, seed=20261022, image_size=128,
                    max_episode_steps=300, stabilization_steps=5, initial_states=states)
            result = eval_core(cfg, training, profile, None, gate=gate, ledger=ledger, device=device,
                initial_loader=initial_loader, adapter_factory=adapter)
    stage_dir = Path(cfg['output']) / args.stage
    e.write_new(stage_dir / 'process.json', dict(science=e.pin(e.science.CONFIG), binding=e.pin(e.binding_path(args.stage)),
        contract=e.pin(e.CONTRACT), GPU=gpu, pid=os.getpid(), ledger=result['ledger'],
        device=str(device), dtype='float32', deterministic=torch.are_deterministic_algorithms_enabled(),
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        matmul_TF32=torch.backends.cuda.matmul.allow_tf32, cudnn_TF32=torch.backends.cudnn.allow_tf32,
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={k: os.environ.get(k) for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'], stage=args.stage)))


if __name__ == '__main__':main()
