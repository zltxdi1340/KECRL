"""Bind and supervise the one authorized completion of the held-out matrix."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import torch

from experiments import execute_libero_v3_adam_reptile_heldout_gpu1_v2 as gpu1
from experiments import libero_v3_adam_reptile_heldout_recovery as recovery
from experiments.libero_formal_execution import Ledger
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_v3_inner_horizon_freeze import dependency_pins

p, e = recovery.p, recovery.e
OUTPUT = p.ROOT / 'results' / (p.RUN + '-eval-recovery-v1')
LOG = gpu1.original.LOG / 'eval-gpu1-recovery-v1'
PARENT_LOG = gpu1.original.LOG / 'eval-gpu1-real'
BINDING = p.ROOT / 'configs' / (p.PREFIX + '-eval-recovery-binding_v1.json')
TEST_PROOF = LOG / 'tests.xml'
SYNTHETIC_PROOF = LOG / 'synthetic-audit.json'
WHITELIST = p.ROOT / 'configs' / (p.PREFIX + '-eval-recovery-whitelist_v1.json')
MODULE = 'experiments.execute_libero_v3_adam_reptile_heldout_recovery'
PARENT_SHA = '870b4a691d1b554d0403a667ff9e3f0a12b1da895f704c972b64aa28f1a7774b'
PARTIAL_SHA = 'e2365497ddbddfdf26b2f1c3e0e0ffe96dc1ebb47f3438c52e2859af00d6d01a'
read = gpu1.original.read


def journal(path):
    value = path.read_bytes()
    p.require(value.endswith(b'\n'), 'durable whole JSONL records')
    return [json.loads(line) for line in value.splitlines()]


def binding_definition():
    cfg, parent = gpu1.validate('eval')
    parent_pin = p.pin(gpu1.BINDING['eval'])
    partial_pin = p.pin(PARENT_LOG / 'partial-archive-integrity.json')
    p.require(parent_pin['sha256'] == PARENT_SHA and partial_pin['sha256'] == PARTIAL_SHA, 'original lineage')
    original = Path(cfg['output'])
    directory = original / 'eval'
    partial = read(partial_pin['path'])
    stopped = read(PARENT_LOG / 'stopped.json')
    progress = read(directory / 'progress.json')
    claim = read(original / 'eval-started.json')
    gpu1.approved.check_gpu_receipt(claim['gpu'])
    p.require(claim['binding'] == parent_pin and claim['no_automatic_retry']
              and not any((directory / name).exists()
                          for name in ('evaluation.json', 'completion.json', 'independent-audit.json'))
              and not (PARENT_LOG / 'eval-audit.log').exists()
              and stopped == dict(error="RuntimeError('stage watchdog wall cap')", processes=[],
                                  no_automatic_retry=True), 'confirmed interrupted parent')
    p.require(partial['stopped'] == p.pin(PARENT_LOG / 'stopped.json')
              and partial['progress'] == p.pin(directory / 'progress.json')
              and partial['journal'] == p.pin(directory / 'episodes.jsonl'), 'fixed original durable journal')
    historical = journal(directory / 'episodes.jsonl')
    lineage = parent['lineage']
    recovery.validate_rows(historical, p.jobs()[:recovery.HISTORICAL], directory, recovery.target_map(lineage))
    p.require({path.name for path in directory.glob('*.npz')}
              == {row['episode_id'] + '.npz' for row in historical}, 'historical archive inventory')
    old_native = sum(row['terminal_step'] + 5 for row in historical)
    old_caps = parent['operation_caps']
    counts = progress['completed_ledger']['counts']
    p.require(progress['completed_ledger']['caps'] == old_caps
              and all(0 <= value['completed'] == value['attempted'] <= old_caps[key] for key, value in counts.items())
              and counts['native_steps']['completed'] == old_native == partial['completed_episode_native_steps']
              and all(counts[key]['completed'] == 0 for key in ('hdf5_reads', 'optimizer_updates', 'sealed_role_reads'))
              and progress['completed_episodes'] == partial['durable_episodes'] == recovery.HISTORICAL
              and progress['last_episode'] == historical[-1]['episode_id']
              and progress['pending_episode'] == p.jobs()[recovery.HISTORICAL]['episode_id']
              and progress['reserved_in_flight_native_steps'] == partial['pending_step_reservation'] == 305,
              'original episode boundary and actual ledger')
    scope = recovery.caps(lineage)
    conservative_total = old_native + progress['reserved_in_flight_native_steps'] + scope['native_steps']
    p.require(conservative_total <= cfg['native_steps_max'], 'original total native budget')
    cfg.update(output=str(OUTPUT), historical_output=str(original), native_steps_max=scope['native_steps'])
    suite = ET.parse(TEST_PROOF).getroot()
    suites = [suite] if suite.tag == 'testsuite' else list(suite)
    p.require(sum(int(row.get('tests', 0)) for row in suites) >= 4
              and all(int(row.get(key, 0)) == 0 for row in suites for key in ('errors', 'failures', 'skipped')),
              'focused regressions')
    synth = read(SYNTHETIC_PROOF)
    p.require(synth['status'] == recovery.AUDIT_STATUS and synth['episodes'] == recovery.TOTAL
              and synth['new_native_steps'] == scope['native_steps']
              and synth['old_verified_native_steps'] == 305*recovery.HISTORICAL
              and synth['real_native_steps'] == synth['original_payload_reads'] == 0
              and synth['primary_pid'] != synth['pid'] and not synth['decision']['retest_authorized'],
              'full synthetic recovery and fresh CPU audit')
    definition = dict(status='authorized_continuation_of_interrupted_heldout_matrix',
        parent_binding=parent_pin, parent_claim=p.pin(original / 'eval-started.json'),
        training_audit=parent['audit'], partial_integrity=partial_pin,
        old_output=str(original), recovery_output=str(OUTPUT),
        historical_archives=[row['archive'] for row in historical], pending_jobs=p.jobs()[recovery.HISTORICAL:],
        targets=lineage['targets'], initial_bank=cfg['initial_banks']['9'],
        original_ledger=partial['progress'], original_verified_native_steps=old_native,
        original_unmeasured_native_steps_max=305, original_native_steps_max=old_caps['native_steps'],
        current_and_recovery_native_steps_max=conservative_total, operation_caps=scope,
        runtime=cfg['runtime'], whitelist=p.pin(WHITELIST),
        dependencies=dependency_pins(WHITELIST, phase='heldout_eval_recovery'),
        evidence=[p.pin(TEST_PROOF), p.pin(SYNTHETIC_PROOF)], qualification_authorized=False,
        retest_authorized=False, no_automatic_retry=True)
    return cfg, lineage, historical, definition


def validate():
    cfg, lineage, historical, definition = binding_definition()
    p.require(read(BINDING) == definition, 'recovery binding drift')
    return cfg, lineage, historical, definition


def prepare():
    p.require(not OUTPUT.exists(), 'exclusive recovery output')
    _, _, _, definition = binding_definition()
    e.durable_json(BINDING, definition)
    validate()
    print(json.dumps(p.pin(BINDING)), flush=True)


def primary():
    cfg, lineage, historical, bound = validate()
    device, gpu = gpu1.approved.runtime(cfg)
    claim = dict(binding=p.pin(BINDING), pid=os.getpid(), gpu=gpu, stage='heldout_recovery',
        dtype=str(torch.get_default_dtype()), deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(), no_automatic_retry=True)
    OUTPUT.mkdir(exist_ok=False)
    e.fsync_directory(OUTPUT.parent)
    e.durable_json(OUTPUT / 'eval-started.json', claim)
    gate = recovery.PayloadGate(cfg, lineage, historical)
    ledger = Ledger(bound['operation_caps'], seconds=cfg['runtime']['closed_loop_wall_seconds_max'])

    def adapter(task, states):
        p.require(task == 9, 'only task9 remains')
        return gpu1.original._build_injected_adapter(suite_name='libero_spatial', task_id=task,
            seed=20261022, image_size=128, max_episode_steps=300, stabilization_steps=5, initial_states=states)

    with gate.installed():
        recovery.run_core(cfg, lineage, historical, gpu1.train.profile(cfg), gate=gate, ledger=ledger,
            device=device, initial_loader=lambda task: recovery.original.load_bank(cfg, gate, task),
            adapter_factory=adapter)
    result = OUTPUT / 'eval' / 'evaluation.json'
    e.durable_json(result.with_name('process.json'), dict(**claim, raw=p.pin(result)))


def audit():
    gpu1.original.cpu()
    cfg, lineage, historical, bound = validate()
    directory = OUTPUT / 'eval'
    claim = read(OUTPUT / 'eval-started.json')
    process = read(directory / 'process.json')
    source = directory / 'evaluation.json'
    p.require(claim['binding'] == p.pin(BINDING) and claim['stage'] == 'heldout_recovery'
              and claim['pid'] != os.getpid() and claim['no_automatic_retry']
              and claim['dtype'] == 'torch.float32' and claim['deterministic'] is True
              and claim['tf32'] is claim['cudnn_tf32'] is False and claim['threads'] == claim['interop'] == 1
              and process == dict(**claim, raw=p.pin(source)), 'independent process provenance')
    gpu1.approved.check_gpu_receipt(claim['gpu'])
    e.durable_json(OUTPUT / 'audit-started.json', dict(pid=os.getpid(), binding=claim['binding'],
                                                       no_automatic_retry=True))
    raw = read(source)
    progress = read(directory / 'progress.json')
    p.require(raw['rows'] == journal(directory / 'episodes.jsonl')
              and progress['completed_episodes'] == len(raw['rows']) == recovery.REMAINING
              and progress['pending_episode'] is None and progress['reserved_in_flight_native_steps'] == 0
              and progress['completed_ledger']['counts'] == raw['ledger']['counts']
              and {str(path) for path in directory.glob('*.npz')} == {row['archive']['path'] for row in raw['rows']},
              'complete durable recovered journal')
    gate = recovery.PayloadGate(cfg, lineage, historical, audit=True)
    with gate.installed(), recovery.original.zero_update_guard(), torch.no_grad():
        report = recovery.audit_core(cfg, lineage, historical, raw, gate=gate, profile=gpu1.train.profile(cfg),
                                     old_native_steps=bound['original_verified_native_steps'])
    p.require(not gate.denials, 'independent scope')
    audit_path = directory / 'independent-audit.json'
    merged_upper = report['retained_native_steps'] + bound['original_unmeasured_native_steps_max']
    p.require(merged_upper <= bound['original_native_steps_max'], 'total physical budget')
    e.durable_json(audit_path, dict(**report, binding=claim['binding'], raw=process['raw'],
        interrupted_run_native_steps_unmeasured_max=bound['original_unmeasured_native_steps_max'],
        total_native_steps_upper=merged_upper, original_validation_passed=False,
        process=p.pin(directory / 'process.json'), pid=os.getpid()))
    all_rows = historical + raw['rows']
    counts = [
        dict(task=task, seed=seed,
             successes={arm: sum(row['success'] for row in all_rows if recovery.identity(row) == (task, seed, arm))
                        for arm in p.ARMS})
        for task in p.TASKS for seed in p.SEEDS
    ]
    completion = dict(status='complete_independently_audited_heldout_540_after_recovery',
        audit=p.pin(audit_path), decision=report['decision'], task_seed_counts=counts,
        retest_authorized=False, qualification_authorized=False)
    e.durable_json(directory / 'completion.json', completion)
    print(json.dumps(completion), flush=True)


def execute():
    cfg, _, _, _ = validate()
    gpu1.hardware()
    p.require(not OUTPUT.exists(), 'exclusive recovery namespace')
    console = LOG / 'real'
    console.mkdir(exist_ok=False)
    records = []
    try:
        for step, seconds in (('primary', cfg['runtime']['closed_loop_wall_seconds_max']), ('audit', 1800)):
            env = {**os.environ, **gpu1.ENV}
            if step == 'audit':
                env['CUDA_VISIBLE_DEVICES'] = ''
            records.append(launch([sys.executable, '-m', MODULE, step], console=console / (step + '.log'),
                 environment=env, seconds=seconds, rss_limit=cfg['runtime']['RSS_limit_bytes']))
    except BaseException as error:
        e.durable_json(console / 'stopped.json', dict(error=repr(error), processes=records, no_automatic_retry=True))
        raise
    e.durable_json(console / 'pipeline.json', dict(processes=records, completion=p.pin(OUTPUT / 'eval/completion.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = dict(prepare=prepare, execute=execute, primary=primary, audit=audit)
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
