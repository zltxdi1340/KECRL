"""One bound GPU0 recovery, preserving the interrupted directory byte-for-byte."""
from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_source_abc_eval_recovery as r
from experiments.run_libero_v3_source_abc import evaluation_native_guard, predict, real_profile
from experiments.libero_action_component_audit_execution import zero_update_guard


def run_core(cfg, lineage, profile, *, gate, ledger, device, initial_loader, adapter_factory):
    e = r.parent.base
    output = Path(cfg['output']) / 'eval'; output.mkdir(parents=True, exist_ok=False)
    r.fsync_directory(output.parent)
    rows, receipts, banks, reset_refs = [], [], {}, {}
    targets = {(x['probe'], x['seed'], x['arm']): x for x in lineage['targets']}
    groups = OrderedDict()
    for job in lineage['pending_jobs']:
        groups.setdefault((job['probe_task'], job['seed'], job['arm']), []).append(job)

    def progress(pending=None):
        r.durable_json(output / 'progress.json', dict(status='episode_admitted' if pending else 'completed_episode_boundary',
            completed_episodes=len(rows), last_episode=rows[-1]['episode_id'] if rows else None,
            pending_episode=pending, reserved_in_flight_native_steps=305 if pending else 0,
            completed_ledger=ledger.snapshot(), no_automatic_retry=True), replace=True)

    try:
        with zero_update_guard(), torch.no_grad():
            for row in lineage['historical_rows']:
                r.parent.checked_pin(gate, ledger, 'historical_sha', row['archive'])
                key = (row['probe_task'], row['seed'], row['initial_state_index'])
                if key in reset_refs: r.require(reset_refs[key] == row['reset'], 'historical reset pairing differs')
                else: reset_refs[key] = row['reset']
            for task in [0, 1]:
                ledger.begin('initial_reads'); ledger.begin('numeric_rows', 20)
                banks[task], receipt = initial_loader(task)
                r.require(len(banks[task]) == 20 and receipt['numeric_rows_decoded'] == list(range(20))
                    and receipt['skipped_rows_numerically_decoded'] == []
                    and receipt['used_pickle_or_torch_deserialization'] is False, 'source rows0..19 only')
                ledger.finish('initial_reads'); ledger.finish('numeric_rows', 20)
                receipts.append(dict(probe=task, **receipt))
            for (probe, seed, arm), jobs in groups.items():
                target = targets[(probe, seed, arm)]; item = target['checkpoint']
                r.parent.checked_pin(gate, ledger, 'checkpoint_sha', item)
                with gate.operation(item['path'], 'load'):
                    cp = ledger.call('checkpoint_load', torch.load, item['path'], map_location='cpu', weights_only=True)
                r.require(cp['identity'] == dict(probe=probe, seed=seed, arm=arm) and cp['updates'] == 500, 'last500 identity')
                model = ledger.call('models', profile['blank_policy'], seed, None).to(device)
                model.load_state_dict(cp['state_dict'], strict=True); model.eval()
                route = profile['validate'](model)
                r.require([name for name, _ in route] == cp['parameter_names']
                    and sum(p.numel() for _, p in route) == profile['policy_parameters'], 'target parameter route')
                before = ledger.call('weight_checks', e.tensor_hash, model.state_dict())
                frozen = ledger.call('frozen_checks', e.frozen_hash, model)
                r.require(before == cp['final_hash'] == target['state_sha256']
                    and frozen == cp['initial_frozen'] == target['frozen_sha256'], 'bound checkpoint tensors differ')
                adapter = ledger.call('adapters', adapter_factory, probe, banks[probe])
                try:
                    with evaluation_native_guard(adapter, ledger) as native:
                        for job in jobs:
                            r.require(ledger.counts['native_steps']['attempted'] + 305 <= cfg['new_native_steps_max'], 'episode reservation exceeds cap')
                            progress(job['episode_id'])
                            native.update(resetting=True, zeros=0)
                            obs, info = ledger.call('resets', adapter.reset, initial_state_index=job['initial_state_index'])
                            native['resetting'] = False
                            r.require(native['zeros'] == 5 and info['step_count'] == 0 and not info['success'], 'reset bookkeeping')
                            summary = ledger.call('observations', e.observation_summary, obs)
                            key = (probe, seed, job['initial_state_index'])
                            if key in reset_refs: r.require(summary == reset_refs[key], 'ABC reset observation differs; zero tolerance')
                            else: reset_refs[key] = summary
                            observations = {key: [value.copy()] for key, value in obs.items()}
                            summaries = [summary]; actions, rewards, terms, truncs = [], [], [], []
                            for step in range(300):
                                action = predict(model, obs, device, ledger)
                                ledger.begin('policy_actions'); native['pending'] = action.copy()
                                obs, reward, terminated, truncated, info = adapter.step(action)
                                ledger.finish('policy_actions')
                                r.require(native['pending'] is None and type(terminated) is type(truncated) is bool
                                    and np.isfinite(reward) and info['step_count'] == step+1
                                    and info['success'] is terminated and not (terminated and truncated), 'native endpoint agreement')
                                summary = ledger.call('observations', e.observation_summary, obs); summaries.append(summary)
                                for key in e.SHAPES: observations[key].append(obs[key].copy())
                                actions.append(action); rewards.append(reward); terms.append(terminated); truncs.append(truncated)
                                if terminated or truncated: break
                            r.require(terminated or (truncated and len(actions) == 300), 'episode incomplete')
                            arrays = {key: np.stack(value) for key, value in observations.items()}
                            arrays.update(actions=np.array(actions, np.float32), rewards=np.array(rewards, np.float64),
                                terminated=np.array(terms, bool), truncated=np.array(truncs, bool))
                            archive = output / (job['episode_id'] + '.npz')
                            archive_pin = ledger.call('archive_writes', r.save_archive, archive, arrays, gate)
                            row = dict(**job, success=terminated, terminal_step=len(actions), reset=summaries[0], terminal=summary,
                                observation_sequence_sha256=e.json_hash(summaries), archive=archive_pin,
                                checkpoint=item, reset_zero_steps=5)
                            r.append_journal(output / 'episodes.jsonl', row)
                            rows.append(row); e.bump(ledger, 'episodes'); progress()
                finally: adapter.close()
                r.require(ledger.call('weight_checks', e.tensor_hash, model.state_dict()) == before
                    and ledger.call('frozen_checks', e.frozen_hash, model) == frozen, 'evaluation changed weights')
                profile['validate'](model); del model, cp
            merged = r.merge_rows(lineage['historical_rows'], rows, e.science.episodes())
            result = dict(status=r.STATUS, profile=profile['name'], rows=rows,
                historical_rows=lineage['historical_rows'], merged_rows=merged,
                decision=e.science.decision(merged), initial_access=receipts,
                ledger=ledger.snapshot(), payload_events=gate.events, denied_payloads=gate.denials,
                original_actual_native_steps=None,
                historical_verified_native_steps_lower_bound=sum(x['terminal_step']+5 for x in lineage['historical_rows']),
                no_automatic_retry=True)
            r.durable_json(output / 'evaluation.json', result); progress(); return result
    except BaseException as error:
        r.durable_json(output / 'stopped.json', dict(status='stopped_recovery_no_retry', error=repr(error),
            rows=rows, ledger=ledger.snapshot(), payload_events=gate.events, denied_payloads=gate.denials))
        raise


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args(); cfg, lineage, _ = r.preflight(args.binding)
    device, gpu = r.parent.runtime(cfg)
    r.claim(cfg, r.pin(args.binding))
    gate, ledger = r.PayloadGate(cfg, lineage, 'primary'), r.BudgetLedger(cfg, lineage)
    from src.environments.libero_initial_state_reader import inspect_initial_bank_header, load_initial_state_rows
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    def initial(task):
        item = cfg['initial_banks'][str(task)]
        with gate.operation(item['path'], 'load'):
            header = inspect_initial_bank_header(item['path'], item)
            return load_initial_state_rows(item['path'], {**item, 'pickle_header_sha256': header['pickle_header_sha256']},
                list(range(20)), authorized_indices=list(range(20)))
    def adapter(task, states):
        return _build_injected_adapter(suite_name='libero_spatial', task_id=task, seed=20261022, image_size=128,
            max_episode_steps=300, stabilization_steps=5, initial_states=states)
    with gate.installed():
        result = run_core(cfg, lineage, real_profile(cfg), gate=gate, ledger=ledger, device=device,
            initial_loader=initial, adapter_factory=adapter)
    r.durable_json(Path(cfg['output']) / 'eval/process.json', dict(binding=r.pin(args.binding), config=r.pin(r.CONFIG),
        lineage=r.pin(r.LINEAGE), contract=r.pin(r.CONTRACT), pid=os.getpid(), GPU=gpu, ledger=result['ledger'],
        device=str(device), dtype='float32', deterministic=torch.are_deterministic_algorithms_enabled(),
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        matmul_TF32=torch.backends.cuda.matmul.allow_tf32, cudnn_TF32=torch.backends.cudnn.allow_tf32,
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={key: os.environ.get(key) for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'], new_episodes=len(result['rows']), merged_episodes=len(result['merged_rows']))), flush=True)


if __name__ == '__main__': main()
