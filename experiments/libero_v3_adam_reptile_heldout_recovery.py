"""Continue the frozen held-out matrix from its durable episode boundary."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_adam_reptile_heldout_eval as original
from experiments.libero_formal_execution import Ledger

p, e = original.p, original.e
HISTORICAL = 405
TOTAL = 540
REMAINING = TOTAL - HISTORICAL
STATUS = 'complete_135_heldout_recovery_pending_audit'
AUDIT_STATUS = 'passed_independent_405_plus_135_heldout_audit'


def validate_rows(rows, jobs, directory, targets):
    p.require(len(rows) == len(jobs), 'exact journal coverage')
    for row, job in zip(rows, jobs):
        p.require(all(type(row[key]) is type(value) and row[key] == value for key, value in job.items()),
                  'fixed episode identity and order')
        p.require(row['archive']['path'] == str(directory / (job['episode_id'] + '.npz')),
                  'fixed archive path')
        p.require(row['checkpoint'] == targets[identity(job)]['checkpoint'], 'fixed checkpoint')
        p.require(type(row['terminal_step']) is int and 1 <= row['terminal_step'] <= 300
                  and row['reset_zero_steps'] == 5, 'episode length and stabilization')


def identity(job):
    return job['probe_task'], job['seed'], job['arm']


def target_map(lineage):
    return {(row['probe'], row['seed'], row['arm']): row for row in lineage['targets']}


def operation_counts(episodes, models, actions):
    return dict(models=models, checkpoint_sha=models, checkpoint_load=models, adapters=models,
                weight_checks=2*models, frozen_checks=2*models, resets=episodes,
                episodes=episodes, archive_writes=episodes, stabilization_steps=5*episodes,
                native_steps=actions+5*episodes, policy_forward=actions, policy_actions=actions,
                frozen_encoder=2*actions, spatial_readout=2*actions, observations=actions+episodes,
                initial_reads=1, numeric_rows=20, hdf5_reads=0, backwards=0, optimizer_updates=0,
                extra_render_calls=0, sealed_role_reads=0)


def caps(lineage):
    jobs = lineage['jobs'][HISTORICAL:]
    p.require(lineage['jobs'] == p.jobs() and len({identity(job) for job in jobs}) == 7
              and {job['probe_task'] for job in jobs} == {9}, 'frozen task9 suffix')
    return dict(historical_sha=HISTORICAL, **operation_counts(REMAINING, 7, REMAINING*300))


class PayloadGate(e.base.PayloadGate):
    def __init__(self, cfg, lineage, historical, *, audit=False):
        super().__init__()
        self.allowed = {}
        active = {identity(job) for job in lineage['jobs'][HISTORICAL:]}
        targets = target_map(lineage)
        p.require(list(targets) == original.train.identities()
                  and len(lineage['targets']) == len(targets), 'exact target roster')
        for ident, target in targets.items():
            checkpoint = original.train.checkpoint(cfg, ident).resolve()
            p.require(target['checkpoint']['path'] == str(checkpoint), 'fixed checkpoint path')
            if audit or ident in active:
                self.allowed[str(checkpoint)] = {'hash', 'load'}
        for row in historical:
            self.allowed[row['archive']['path']] = {'hash', 'load'} if audit else {'hash'}
        for job in lineage['jobs'][HISTORICAL:]:
            path = Path(cfg['output']) / 'eval' / (job['episode_id'] + '.npz')
            self.allowed[str(path)] = {'hash', 'load'} if audit else {'write', 'hash'}
        if not audit:
            self.allowed[cfg['initial_banks']['9']['path']] = {'load'}

    def operation(self, path, kind):
        p.require(kind in self.allowed.get(str(Path(path).resolve()), set()), 'recovery payload scope')
        return super().operation(path, kind)


def correlate_reset(refs, row, summary):
    key = row['probe_task'], row['seed'], row['initial_state_index']
    p.require(refs.setdefault(key, summary) == summary, 'strict cross-process reset mismatch')


def rollout(job, adapter, model, device, ledger, native, reset_refs):
    native.update(resetting=True, zeros=0)
    obs, info = ledger.call('resets', adapter.reset, initial_state_index=job['initial_state_index']-p.ROWS[0])
    native['resetting'] = False
    p.require(native['zeros'] == 5 and info['step_count'] == 0 and not info['success'], 'reset bookkeeping')
    summary = ledger.call('observations', e.base.observation_summary, obs)
    correlate_reset(reset_refs, job, summary)
    observations = {key: [obs[key].copy()] for key in e.base.SHAPES}
    summaries = [summary]
    actions, rewards, terms, truncs = [], [], [], []
    for step in range(300):
        action = original.predict(model, obs, device, ledger)
        ledger.begin('policy_actions')
        native['pending'] = action.copy()
        obs, reward, terminated, truncated, info = adapter.step(action)
        ledger.finish('policy_actions')
        p.require(native['pending'] is None and type(terminated) is type(truncated) is bool
                  and np.isfinite(reward) and info['step_count'] == step+1
                  and info['success'] is terminated and not (terminated and truncated), 'native endpoint')
        summaries.append(ledger.call('observations', e.base.observation_summary, obs))
        for key in observations:
            observations[key].append(obs[key].copy())
        actions.append(action)
        rewards.append(reward)
        terms.append(terminated)
        truncs.append(truncated)
        if terminated or truncated:
            break
    p.require(terminated or (truncated and len(actions) == 300), 'complete native endpoint')
    arrays = {key: np.stack(values) for key, values in observations.items()}
    arrays.update(actions=np.array(actions, np.float32), rewards=np.array(rewards, np.float64),
                  terminated=np.array(terms, bool), truncated=np.array(truncs, bool))
    return arrays, dict(**job, success=terminated, terminal_step=len(actions), reset=summaries[0],
                        terminal=summaries[-1], observation_sequence_sha256=e.json_hash(summaries),
                        reset_zero_steps=5)


def run_core(cfg, lineage, historical, profile, *, gate, ledger, device, initial_loader, adapter_factory):
    output = Path(cfg['output']) / 'eval'
    output.mkdir(exist_ok=False)
    e.fsync_directory(output.parent)
    jobs = lineage['jobs'][HISTORICAL:]
    targets = target_map(lineage)
    validate_rows(historical, lineage['jobs'][:HISTORICAL], Path(cfg['historical_output']) / 'eval', targets)
    groups = {}
    for job in jobs:
        groups.setdefault(identity(job), []).append(job)
    rows, reset_refs = [], {}

    def progress(pending=None):
        e.durable_json(output / 'progress.json', dict(
            completed_episodes=len(rows), last_episode=rows[-1]['episode_id'] if rows else None,
            pending_episode=pending, reserved_in_flight_native_steps=305 if pending else 0,
            completed_ledger=ledger.snapshot(), no_automatic_retry=True), replace=True)

    with original.zero_update_guard(), torch.no_grad():
        for row in historical:
            e.base.checked_pin(gate, ledger, 'historical_sha', row['archive'])
            correlate_reset(reset_refs, row, row['reset'])
        ledger.begin('numeric_rows', 20)
        states, receipt = ledger.call('initial_reads', initial_loader, 9)
        check_initial(cfg, receipt)
        p.require(len(states) == 20, 'only twenty task9 final states')
        ledger.finish('numeric_rows', 20)
        for (probe, seed, arm), group in groups.items():
            target = targets[(probe, seed, arm)]
            item = target['checkpoint']
            e.base.checked_pin(gate, ledger, 'checkpoint_sha', item)
            with gate.operation(item['path'], 'load'):
                cp = ledger.call('checkpoint_load', torch.load, item['path'], map_location='cpu', weights_only=True)
            validate_checkpoint(cp, target)
            model = ledger.call('models', profile['blank_policy'], seed, None).to(device)
            model.load_state_dict(cp['state_dict'], strict=True)
            model.eval()
            route = profile['validate'](model)
            p.require([name for name, _ in route] == cp['parameter_names']
                      and sum(param.numel() for _, param in route) == profile['policy_parameters'], 'fixed route')
            before = ledger.call('weight_checks', e.tensor_hash, model.state_dict())
            frozen = ledger.call('frozen_checks', e.frozen_hash, model)
            p.require(before == cp['final_hash'] and frozen == target['frozen'], 'checkpoint signatures')
            adapter = ledger.call('adapters', adapter_factory, probe, states)
            try:
                with original.evaluation_native_guard(adapter, ledger) as native:
                    for job in group:
                        p.require(ledger.counts['native_steps']['attempted'] + 305 <= cfg['native_steps_max'],
                                  'whole episode reservation exceeds cap')
                        progress(job['episode_id'])
                        arrays, row = rollout(job, adapter, model, device, ledger, native, reset_refs)
                        row['archive'] = ledger.call('archive_writes', e.save_archive,
                                                     output / (job['episode_id'] + '.npz'), arrays, gate)
                        row['checkpoint'] = item
                        e.append_journal(output / 'episodes.jsonl', row)
                        rows.append(row)
                        ledger.begin('episodes')
                        ledger.finish('episodes')
                        progress()
            finally:
                adapter.close()
            p.require(ledger.call('weight_checks', e.tensor_hash, model.state_dict()) == before
                      and ledger.call('frozen_checks', e.frozen_hash, model) == frozen, 'unchanged weights')
            profile['validate'](model)
            del model, cp
    validate_rows(rows, jobs, output, targets)
    result = dict(status=STATUS, profile=profile['name'], rows=rows, initial_access=receipt,
                  ledger=ledger.snapshot(), denied_payloads=gate.denials, no_automatic_retry=True)
    e.durable_json(output / 'evaluation.json', result)
    progress()
    return result


def validate_checkpoint(cp, target):
    p.require(cp['identity'] == {key: target[key] for key in ('probe', 'seed', 'arm')}
              and cp['updates'] == target['updates'] == 500 and cp['initial_hash'] == target['initial_hash']
              and cp['initial_frozen'] == target['frozen'], 'audited last500 provenance')


def check_initial(cfg, receipt):
    bank = cfg['initial_banks']['9']
    p.require(receipt['numeric_rows_decoded'] == list(p.ROWS)
              and receipt['skipped_rows_numerically_decoded'] == [] and not receipt['skipped_rows_buffered']
              and receipt['used_pickle_or_torch_deserialization'] is False
              and receipt['source_path'] == bank['path'] and receipt['container_sha256'] == bank['sha256']
              and receipt['global_to_local_index'] == {str(i): i-p.ROWS[0] for i in p.ROWS}
              and set(receipt['selected_row_sha256']) == {str(i) for i in p.ROWS}, 'fixed selective row access')


def audit_core(cfg, lineage, historical, raw, *, gate, profile, old_native_steps):
    c = original.Checks()
    c.equal(lineage['jobs'], p.jobs(), 'fixed full matrix')
    c.equal(raw['status'], STATUS, 'complete recovery required')
    c.equal(raw['profile'], profile['name'], 'fixed model profile')
    c.equal(raw['no_automatic_retry'], True, 'no retry')
    c.equal(raw['denied_payloads'], [], 'no bypass attempts')
    targets = target_map(lineage)
    validate_rows(historical, p.jobs()[:HISTORICAL], Path(cfg['historical_output']) / 'eval', targets)
    validate_rows(raw['rows'], p.jobs()[HISTORICAL:], Path(cfg['output']) / 'eval', targets)
    check_initial(cfg, raw['initial_access'])
    old_actions = sum(row['terminal_step'] for row in historical)
    new_actions = sum(row['terminal_step'] for row in raw['rows'])
    c.equal(old_native_steps, old_actions + 5*HISTORICAL, 'original durable physical steps')
    expected = dict(historical_sha=HISTORICAL, **operation_counts(REMAINING, 7, new_actions))
    ledger = raw['ledger']
    c.equal(ledger['caps'], caps(lineage), 'frozen recovery caps')
    c.equal(ledger['counts'], {key: dict(attempted=value, completed=value) for key, value in expected.items()},
            'actual recovery operations')
    c.require(all(value <= ledger['caps'][key] for key, value in expected.items())
              and 0 <= ledger['elapsed_seconds'] <= cfg['runtime']['closed_loop_wall_seconds_max'],
              'hard recovery budgets')
    reads = Ledger(dict(archives=TOTAL, checkpoint_sha=27, checkpoints=27), seconds=1800)
    reset_refs = {}
    merged = historical + raw['rows']
    for row in merged:
        c.require(type(row['success']) is bool, 'typed episode result')
        arrays = reads.call('archives', original.read_episode, row['archive'], gate)
        n = row['terminal_step']
        for key, shape in e.base.SHAPES.items():
            value = arrays[key]
            c.require(value.shape == (n+1, *shape)
                      and value.dtype == (np.uint8 if key.endswith('rgb') else np.float32)
                      and np.isfinite(value).all(), 'public observation schema')
        c.require(arrays['actions'].shape == (n, 7) and arrays['actions'].dtype == np.float32
                  and np.isfinite(arrays['actions']).all() and np.abs(arrays['actions']).max() <= 1, 'action schema')
        c.require(arrays['rewards'].shape == (n,) and arrays['rewards'].dtype == np.float64
                  and np.isfinite(arrays['rewards']).all(), 'reward schema')
        for key in ('terminated', 'truncated'):
            c.require(arrays[key].shape == (n,) and arrays[key].dtype == bool
                      and not arrays[key][:-1].any(), 'no steps after done')
        c.equal(bool(arrays['terminated'][-1]), row['success'], 'native success')
        c.equal(bool(arrays['truncated'][-1]), not row['success'], 'native timeout')
        c.require(row['success'] or n == 300, 'timeout horizon')
        summaries = []
        for i in range(n+1):
            summary = original.independent_summary({key: arrays[key][i] for key in e.base.SHAPES})
            summaries.append({key: summary[key] for key in ('observation_sha256', 'component_sha256')})
        c.equal(summaries[0], row['reset'], 'independent reset')
        c.equal(summaries[-1], row['terminal'], 'independent endpoint')
        c.equal(e.json_hash(summaries), row['observation_sequence_sha256'], 'every frame digest')
        correlate_reset(reset_refs, row, summaries[0])
    signatures = []
    for target in lineage['targets']:
        item = target['checkpoint']
        e.base.checked_pin(gate, reads, 'checkpoint_sha', item)
        with gate.operation(item['path'], 'load'):
            cp = reads.call('checkpoints', torch.load, item['path'], map_location='cpu', weights_only=True)
        validate_checkpoint(cp, target)
        names, state = cp['parameter_names'], cp['state_dict']
        c.require(len(names) == len(set(names)) and set(names) <= set(state), 'parameter route')
        c.equal(sum(state[name].numel() for name in names), profile['policy_parameters'], 'fixed model capacity')
        c.require(all(torch.is_tensor(value) and bool(torch.isfinite(value).all()) for value in state.values())
                  and all(state[name].dtype == torch.float32 for name in names), 'finite checkpoint / FP32')
        final = e.tensor_hash(state)
        frozen = e.tensor_hash({key: value for key, value in state.items() if key not in set(names)})
        c.equal(final, cp['final_hash'], 'endpoint signature')
        c.equal(frozen, target['frozen'], 'frozen signature')
        signatures.append(dict(checkpoint=item, state_sha256=final, frozen_sha256=frozen))
        del cp, state
    decision = original.independent_decision(merged)
    c.equal(decision, p.summarize(merged), 'independent paired outcomes')
    return dict(status=AUDIT_STATUS, checks=c.count, episodes=TOTAL, historical_episodes=HISTORICAL,
                recovered_episodes=REMAINING, public_frames_checked=old_actions+new_actions+TOTAL,
                old_verified_native_steps=old_native_steps, new_native_steps=expected['native_steps'],
                retained_native_steps=old_native_steps+expected['native_steps'],
                actual_new_operations=expected, audit_reads=reads.snapshot(), checkpoints=signatures,
                decision=decision, qualification_authorized=False, retest_authorized=False)
