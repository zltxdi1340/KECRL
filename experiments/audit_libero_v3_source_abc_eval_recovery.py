"""Fresh CPU audit of all360 source episodes with explicit99+261 lineage."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_source_abc_eval_recovery as r
from experiments.audit_libero_v3_source_abc import Checks, independent_decision, read_episode
from experiments.audit_libero_flip_replay import independent_summary
from experiments.libero_action_component_audit_execution import zero_update_guard
from experiments.libero_formal_execution import Ledger


def audit_core(cfg, lineage, raw, *, gate, expected_profile, expected_parameters=1499144):
    e = r.parent.base; c = Checks()
    c.equal(raw['status'], r.STATUS, 'complete261 recovery required')
    c.equal(raw['profile'], expected_profile, 'fixed policy profile')
    c.equal(raw['historical_rows'], lineage['historical_rows'], 'historical read-only rows changed')
    c.equal(raw['original_actual_native_steps'], None, 'lost original ledger must remain unknown')
    c.equal(raw['no_automatic_retry'], True, 'no recovery retry')
    merged = r.merge_rows(lineage['historical_rows'], raw['rows'], e.science.episodes())
    c.equal(raw['merged_rows'], merged, 'merged provenance differs')
    targets = {(x['probe'], x['seed'], x['arm']): x for x in lineage['targets']}
    operations = Ledger(dict(archive_read=360, checkpoint_sha=18, checkpoint_load=18, tensor_hash=18,
        frozen_hash=18, model_forward=0, gradient=0, optimizer_update=0, HDF5_read=0, initial_read=0, native_step=0), seconds=1800)
    reset_refs = {}; native_actions = 0; observations = 0
    for row, job in zip(merged, e.science.episodes()):
        for key, value in job.items(): c.equal(row[key], value, 'merged fixed identity/order')
        c.require(type(row['success']) is bool and type(row['terminal_step']) is int
            and 1 <= row['terminal_step'] <= 300, 'endpoint types')
        c.equal(row['checkpoint'], targets[(row['probe_task'], row['seed'], row['arm'])]['checkpoint'], 'last500 provenance')
        c.equal(row['reset_zero_steps'], 5, 'five zero steps')
        a = operations.call('archive_read', read_episode, row['archive'], gate); n = row['terminal_step']
        native_actions += n; observations += n + 1
        for key, shape in e.SHAPES.items():
            c.require(a[key].shape == (n+1, *shape) and a[key].dtype == (np.uint8 if key.endswith('rgb') else np.float32)
                and np.isfinite(a[key]).all(), 'four public observation arrays')
        c.require(a['actions'].shape == (n, 7) and a['actions'].dtype == np.float32
            and np.isfinite(a['actions']).all() and np.max(np.abs(a['actions'])) <= 1, 'actions')
        c.require(a['rewards'].shape == (n,) and a['rewards'].dtype == np.float64
            and np.isfinite(a['rewards']).all(), 'rewards')
        for key in ['terminated', 'truncated']:
            c.require(a[key].shape == (n,) and a[key].dtype == bool and not a[key][:-1].any(), 'no steps after done')
        c.equal(bool(a['terminated'][-1]), row['success'], 'native success')
        c.equal(bool(a['truncated'][-1]), not row['success'], 'native timeout')
        if not row['success']: c.equal(n, 300, 'timeout horizon')
        summaries = []
        for i in range(n+1):
            summary = independent_summary({key: a[key][i] for key in e.SHAPES})
            summaries.append({key: summary[key] for key in ['observation_sha256','component_sha256']})
        c.equal(summaries[0], row['reset'], 'independent reset digest')
        c.equal(summaries[-1], row['terminal'], 'independent terminal digest')
        c.equal(e.json_hash(summaries), row['observation_sequence_sha256'], 'every-frame digest')
        key = (row['probe_task'], row['seed'], row['initial_state_index'])
        if key in reset_refs: c.equal(summaries[0], reset_refs[key], 'strict cross-process ABC reset pairing')
        else: reset_refs[key] = summaries[0]
    checkpoint_results = []
    for target in lineage['targets']:
        item = target['checkpoint']; r.parent.checked_pin(gate, operations, 'checkpoint_sha', item)
        with gate.operation(item['path'], 'load'):
            cp = operations.call('checkpoint_load', torch.load, item['path'], map_location='cpu', weights_only=True)
        c.equal(cp['identity'], {key: target[key] for key in ['probe','seed','arm']}, 'checkpoint identity')
        c.equal(cp['updates'], 500, 'last500 unchanged')
        names = cp['parameter_names']; state = cp['state_dict']
        c.equal(len(names), len(set(names)), 'unique trainable route')
        c.equal(sum(state[name].numel() for name in names), expected_parameters, 'same policy capacity')
        state_hash = operations.call('tensor_hash', e.tensor_hash, state)
        frozen_hash = operations.call('frozen_hash', e.tensor_hash, {name: value for name, value in state.items() if name not in set(names)})
        c.equal(state_hash, cp['final_hash'], 'checkpoint final tensor hash')
        c.equal(state_hash, target['state_sha256'], 'pre-recovery audited tensor hash')
        c.equal(frozen_hash, cp['initial_frozen'], 'frozen state unchanged')
        c.equal(frozen_hash, target['frozen_sha256'], 'bound frozen hash')
        checkpoint_results.append(dict(checkpoint=item, state_sha256=state_hash, frozen_sha256=frozen_hash))
        del cp, state
    new_actions = sum(x['terminal_step'] for x in raw['rows']); m = 14; n = 261
    expected = dict(historical_sha=99, checkpoint_sha=m, checkpoint_load=m, models=m, weight_checks=2*m,
        frozen_checks=2*m, adapters=m, resets=n, episodes=n, archive_writes=n,
        stabilization_steps=5*n, native_steps=new_actions+5*n, policy_forward=new_actions, policy_actions=new_actions,
        frozen_encoder=2*new_actions, spatial_readout=2*new_actions, observations=new_actions+n,
        initial_reads=2, numeric_rows=40, hdf5_reads=0, backwards=0, optimizer_updates=0, extra_render_calls=0, sealed_role_reads=0)
    c.equal(raw['ledger']['caps'], r.caps(cfg, lineage), 'recovery caps')
    c.equal(set(raw['ledger']['counts']), set(expected), 'all operation counters')
    for key, value in expected.items():
        c.equal(raw['ledger']['counts'][key], dict(attempted=value, completed=value), 'actual recovery count: '+key)
        c.require(value <= raw['ledger']['caps'][key], 'operation cap: '+key)
    c.require(0 <= raw['ledger']['elapsed_seconds'] <= cfg['runtime']['closed_loop_wall_seconds_max'], 'wall cap')
    c.equal([x['probe'] for x in raw['initial_access']], [0, 1], 'two source banks only')
    for receipt in raw['initial_access']:
        c.equal(receipt['numeric_rows_decoded'], list(range(20)), 'source initial rows0..19 only')
        c.equal(receipt['skipped_rows_numerically_decoded'], [], 'no sealed row decoding')
        c.equal(receipt['used_pickle_or_torch_deserialization'], False, 'selective initial decoding')
    c.equal(raw['denied_payloads'], [], 'no bypass attempt')
    decision = independent_decision(merged)
    c.equal(raw['decision'], decision, 'independent preregistered paired gate')
    historical_actions = sum(x['terminal_step'] for x in lineage['historical_rows'])
    c.equal(raw['historical_verified_native_steps_lower_bound'], historical_actions+495, 'historical retained-step provenance')
    return dict(status='passed_independent99_plus261_source_ABC360_audit', checks=c.count,
        merged_episodes=360, historical_read_only_episodes=99, new_episodes=261,
        public_observation_frames_checked=observations, decision=decision,
        actual_new_operations=expected, CPU_audit_operations=operations.snapshot(), checkpoints=checkpoint_results,
        original_actual_native_steps=None, historical_verified_native_steps_lower_bound=historical_actions+495,
        new_actual_native_steps=new_actions+1305, merged_retained_native_steps=historical_actions+new_actions+1800,
        original_attempt_conservative_steps_max=109800, cumulative_conservative_steps_max=189405,
        validation_authorized=False, heldout_authorized=False, qualification_authorized=False,
        active_SPT_accepted=False, module_registered=False)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args(); r.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'fresh CPU audit required')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cfg, lineage, _ = r.preflight(args.binding); output = Path(cfg['output']) / 'eval'
    r.durable_json(Path(cfg['output']) / 'audit-started.json', dict(pid=os.getpid(), binding=r.pin(args.binding), no_retry=True))
    try:
        process_path = output / 'process.json'; process = json.loads(process_path.read_text())
        claim = json.loads((Path(cfg['output']) / 'eval-started.json').read_text())
        r.require(claim == dict(stage='recovery_eval', binding=r.pin(args.binding), pid=process['pid'], no_automatic_retry=True), 'single bound recovery')
        r.require(process['pid'] != os.getpid() and process['binding'] == r.pin(args.binding)
            and process['config'] == r.pin(r.CONFIG) and process['lineage'] == r.pin(r.LINEAGE)
            and process['contract'] == r.pin(r.CONTRACT) and process['device'] == 'cuda:0'
            and process['dtype'] == 'float32' and process['deterministic'] is True
            and process['matmul_TF32'] is process['cudnn_TF32'] is False
            and process['torch_threads'] == process['interop_threads'] == 1
            and process['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
            and process['CPU_thread_environment'] == {key:'1' for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}, 'bound GPU0 runtime')
        raw_path = output / 'evaluation.json'; raw = json.loads(raw_path.read_text())
        journal = [json.loads(line) for line in (output / 'episodes.jsonl').read_text().splitlines()]
        progress = json.loads((output / 'progress.json').read_text())
        r.require(journal == raw['rows'] and process['ledger'] == raw['ledger'], 'durable journal/process mismatch')
        r.require(progress['completed_episodes'] == 261 and progress['pending_episode'] is None
            and progress['reserved_in_flight_native_steps'] == 0
            and progress['completed_ledger']['counts'] == raw['ledger']['counts'], 'durable completed ledger mismatch')
        gate = r.PayloadGate(cfg, lineage, 'audit')
        with gate.installed(), zero_update_guard(), torch.no_grad():
            report = audit_core(cfg, lineage, raw, gate=gate, expected_profile='fixed_v3')
        r.durable_json(output / 'independent-audit.json', dict(**report, raw=r.pin(raw_path), process=r.pin(process_path),
            lineage=r.pin(r.LINEAGE), binding=r.pin(args.binding), pid=os.getpid(), payload_events=gate.events))
        r.durable_json(output / 'completion.json', dict(status='complete_independently_audited_source_ABC360_recovery_v1',
            evaluation=r.pin(raw_path), audit=r.pin(output / 'independent-audit.json'), lineage=r.pin(r.LINEAGE), decision=report['decision']))
        print(json.dumps(dict(status=report['status'], checks=report['checks'], decision=report['decision'])), flush=True)
    except BaseException as error:
        r.durable_json(output / 'audit-stopped.json', dict(status='audit_rejected_no_retry', error=repr(error)))
        raise


if __name__ == '__main__': main()
