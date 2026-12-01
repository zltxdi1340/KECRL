"""Bound recovery of the same source probe cohort; no training authority."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
import os
from pathlib import Path

from experiments import libero_v3_source_abc_training_v2 as parent
from experiments.libero_formal_execution import Ledger

ROOT, require, pin = parent.ROOT, parent.require, parent.pin
CONFIG = ROOT / 'configs/libero-v3-source-abc-eval-recovery_v1.json'
LINEAGE = ROOT / 'configs/libero-v3-source-abc-eval-recovery-lineage_v1.json'
CONTRACT = ROOT / 'configs/libero-v3-source-abc-eval-recovery-contract_v1.json'
AUTH = ROOT / 'configs/libero-v3-source-abc-eval-recovery-authorization_v1.json'
BINDING = ROOT / 'configs/libero-v3-source-abc-eval-recovery-binding_v1.json'
LOG = ROOT / 'logs/libero-v3-source-abc-eval-recovery-20261123-v1'
INSPECTION = ROOT / 'logs/libero-v3-source-abc-step4-reboot-inspection-20261123-v1/inspection.json'
INVENTORY = INSPECTION.with_name('recovery-inventory.json')
CODE = ['experiments/libero_v3_source_abc_eval_recovery.py',
    'experiments/run_libero_v3_source_abc_eval_recovery.py',
    'experiments/audit_libero_v3_source_abc_eval_recovery.py',
    'experiments/execute_libero_v3_source_abc_eval_recovery.py']
TEST = 'tests/test_libero_v3_source_abc_eval_recovery.py'
DOC = 'docs/libero-v3-source-abc-eval-recovery-protocol-2026-11-23.md'
STATUS = 'complete261_recovery_pending_independent360_audit'


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def durable_json(path, value, *, replace=False):
    """Exclusive historical outputs; only the new progress receipt is replaced."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if replace:
        require(path.name == 'progress.json', 'only new progress may be replaced')
        target = path.with_name(path.name + '.pending')
    else: target = path
    with target.open('x') as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False); handle.write('\n')
        handle.flush(); os.fsync(handle.fileno())
    if replace: os.replace(target, path)
    fsync_directory(path.parent)


def append_journal(path, row):
    with Path(path).open('a') as handle:
        handle.write(json.dumps(row, sort_keys=True) + '\n'); handle.flush(); os.fsync(handle.fileno())
    fsync_directory(Path(path).parent)


def save_archive(path, arrays, gate):
    import numpy as np
    path = Path(path)
    with gate.operation(path, 'write'):
        with path.open('xb') as handle:
            np.savez_compressed(handle, **arrays); handle.flush(); os.fsync(handle.fileno())
        fsync_directory(path.parent)
    with gate.operation(path, 'hash'): return pin(path)


def partition(jobs, historical):
    require(len(jobs) == 360 and len({r['episode_id'] for r in jobs}) == 360, 'exact360 job plan')
    require(len(historical) == 99 and len({r['episode_id'] for r in historical}) == 99, '99 unique historical rows')
    lookup = {r['episode_id']: r for r in jobs}
    for row in historical:
        require(row['episode_id'] in lookup, 'historical identity outside cohort')
        require(all(row[k] == v and type(row[k]) is type(v) for k, v in lookup[row['episode_id']].items()), 'historical identity changed')
    ids = {r['episode_id'] for r in historical}
    pending = [r for r in jobs if r['episode_id'] not in ids]
    require(len(pending) == 261, 'exact261 remaining jobs')
    return pending


def merge_rows(historical, recovered, jobs):
    pending = partition(jobs, historical)
    require(len(recovered) == 261, 'incomplete recovery cannot assess gate')
    for row, job in zip(recovered, pending):
        require(all(row[k] == v and type(row[k]) is type(v) for k, v in job.items()), 'recovery order/identity changed')
        require(type(row['success']) is bool and type(row['terminal_step']) is int
            and 1 <= row['terminal_step'] <= 300, 'typed endpoint required')
    all_rows = historical + recovered
    require(len({r['episode_id'] for r in all_rows}) == 360, 'duplicate merged identity')
    indexed = {r['episode_id']: r for r in all_rows}
    return [indexed[r['episode_id']] for r in jobs]


def metadata():
    """Read only code/config and existing JSON/JSONL provenance, never payload SHA."""
    cfg, bound = parent.preflight(parent.binding_path('eval'), 'eval')
    inspection = json.loads(INSPECTION.read_text()); inventory = json.loads(INVENTORY.read_text())
    require(inventory['inspection'] == pin(INSPECTION) and inspection['binding'] == pin(parent.binding_path('eval')),
        'original inspection provenance changed')
    require(inspection['status'] == 'post_reboot_partial_inspection_only_no360_completion'
        and not inspection['original360_independent_audit_passed'], 'actual interrupted run required')
    journal = Path(cfg['output']) / 'eval/episodes.jsonl'
    require(pin(journal) == inspection['journal'], 'original interrupted journal changed')
    raw = journal.read_bytes(); pos = raw.find(b'\0')
    require(pos == inspection['journal_first_NUL'] and raw.count(b'\0') == inspection['journal_NUL_bytes'], 'original NUL evidence changed')
    prefix = raw[:pos]; require(prefix.endswith(b'\n'), 'complete original metadata prefix')
    original_rows = [json.loads(line) for line in prefix.splitlines()]
    good = {r['episode_id']: r for r in inspection['archive_results'] if r['status'] == 'passed_partial_archive_content_check'}
    historical = [r for r in original_rows if r['episode_id'] in good]
    require(all(r['archive'] == good[r['episode_id']]['archive'] for r in historical), 'historical archive pins changed')
    pending = partition(parent.science.episodes(), historical)
    require(pending == inventory['recovery_proposal_only']['pending_jobs'], 'pending inventory changed')
    training = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
    targets = inspection['targets']
    require(len(targets) == 18 and all(r['status'] == 'passed' for r in targets)
        and [r['checkpoint'] for r in targets] == bound['target_checkpoints']
        == [r['checkpoint'] for r in training['targets']], '18 audited checkpoint references required')
    lineage = dict(kind='same_cohort_recovery_lineage_v1', inspection=pin(INSPECTION), inventory=pin(INVENTORY),
        interrupted_journal=pin(journal), historical_rows=historical, pending_jobs=pending, targets=targets,
        excluded_damaged=inventory['damaged_archive_expected_observed'], excluded_empty=inventory['empty_unindexed_archives'])
    new = dict(kind='v3_source_ABC_eval_recovery_v1', version=1, parent_binding=pin(parent.binding_path('eval')),
        training_completion=parent.training_receipt(cfg), policy=cfg['policy'], runtime=cfg['runtime'], versions=cfg['versions'],
        continuation=cfg['continuation'], closed_loop=cfg['closed_loop'],
        output=str(ROOT / 'results/libero-v3-source-abc-eval-recovery-20261123-v1'),
        original_output=cfg['output'], allowed_tasks=[0, 1], initial_indices=list(range(20)),
        historical_rows=99, new_episodes=261, merged_episodes=360, new_native_steps_max=79605,
        original_exact_native_steps=None, original_verified_native_steps_lower_bound=19472,
        original_attempt_conservative_steps_max=109800, cumulative_conservative_steps_max=189405,
        initial_banks=parent.base.declared_inputs(cfg)['initial_banks'],
        optimizer_updates=0, HDF5_reads=0, private_coordinate_inputs=0,
        validation_authorized=False, heldout_authorized=False, qualification_authorized=False,
        no_automatic_retry=True, interpretation='same audited policies/source-internal cohort across two execution processes')
    return new, lineage, bound


def caps(cfg, lineage):
    n = len(lineage['pending_jobs']); m = len({(r['probe_task'], r['seed'], r['arm']) for r in lineage['pending_jobs']})
    require(n == 261 and m == 14 and n*305 == cfg['new_native_steps_max'], 'fixed recovery envelope')
    return dict(historical_sha=99, checkpoint_sha=m, checkpoint_load=m, models=m, weight_checks=2*m,
        frozen_checks=2*m, adapters=m, resets=n, episodes=n, archive_writes=n,
        stabilization_steps=5*n, native_steps=305*n, policy_forward=300*n, policy_actions=300*n,
        frozen_encoder=600*n, spatial_readout=600*n, observations=301*n, initial_reads=2, numeric_rows=40,
        hdf5_reads=0, backwards=0, optimizer_updates=0, extra_render_calls=0, sealed_role_reads=0)


class BudgetLedger(Ledger):
    def __init__(self, cfg, lineage):
        self.cfg = cfg
        super().__init__(caps(cfg, lineage), seconds=cfg['runtime']['closed_loop_wall_seconds_max'])
    def check_time(self):
        import resource
        super().check_time()
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024 <= self.cfg['runtime']['RSS_limit_bytes'], 'recovery RSS cap')
        import torch
        if torch.cuda.is_initialized():
            require(torch.cuda.memory_allocated() <= self.cfg['runtime']['CUDA_allocated_limit_bytes'], 'recovery CUDA allocation cap')


class PayloadGate(parent.PayloadGate):
    def __init__(self, cfg, lineage, mode):
        super().__init__(); require(mode in ['primary', 'audit'], 'recovery gate mode')
        self.allowed = {}
        def admit(item, kinds): self.allowed[item['path']] = set(kinds)
        for row in lineage['historical_rows']: admit(row['archive'], ['hash', 'load'] if mode == 'audit' else ['hash'])
        active = {(r['probe_task'], r['seed'], r['arm']) for r in lineage['pending_jobs']}
        for row in lineage['targets']:
            if mode == 'audit' or (row['probe'], row['seed'], row['arm']) in active: admit(row['checkpoint'], ['hash', 'load'])
        if mode == 'primary':
            for item in cfg['initial_banks'].values(): admit(item, ['load'])
        for job in lineage['pending_jobs']:
            path = str(Path(cfg['output']) / 'eval' / (job['episode_id'] + '.npz'))
            self.allowed[path] = {'hash', 'load'} if mode == 'audit' else {'write', 'hash'}
    @contextmanager
    def operation(self, path, kind):
        resolved = str(Path(path).resolve())
        require(kind in self.allowed.get(resolved, set()), 'outside recovery payload scope: ' + resolved)
        with super().operation(path, kind): yield


def authority():
    return dict(authority='Explicit user approval after reboot: versioned recovery of261, zero training, new79605 physical steps',
        historical_read_only=99, new_episodes=261, new_native_steps_max=79605, target_checkpoints=18,
        optimizer_updates=0, HDF5_reads=0, private_coordinate_inputs=0, physical_gpu=0,
        validation_authorized=False, heldout_authorized=False, qualification_authorized=False, no_automatic_retry=True)


def contract(cfg, lineage):
    return dict(kind='v3_source_ABC_recovery_execution_contract_v1', config=pin(CONFIG), lineage=pin(LINEAGE),
        parent_binding=cfg['parent_binding'], training_completion=cfg['training_completion'],
        primary_caps=caps(cfg, lineage), historical_SHA_before_primary=99, historical_numeric_reads_in_primary=0,
        main_checkpoint_loads=14, independent_CPU_checkpoint_loads=18,
        original_exact_native_steps=None, original_verified_native_steps_lower_bound=19472,
        original_attempt_conservative_steps_max=109800, new_native_steps_max=79605,
        old_plus_new_conservative_steps_max=189405,
        durability='archive content+directory fsync before journal fsync; per-episode write-ahead305 reservation and completed ledger',
        CPU_audit='all360 archives, independent per-frame hashes/reset pairing/gate, all18 checkpoint tensor/frozen hashes; no initial/HDF reread',
        RGB_and_public_reset_tolerance=0, later_partitions='sealed regardless of gate', no_automatic_retry=True)


def prepare(validation):
    if BINDING.exists(): preflight(BINDING); return BINDING
    cfg, lineage, old = metadata()
    require(not Path(cfg['output']).exists(), 'fresh recovery output required')
    proof = next((r for r in validation if Path(r['path']).name == 'verification.json'), None)
    require(proof is not None and all(pin(r['path']) == r for r in validation), 'current recovery validation required')
    v = json.loads(Path(proof['path']).read_text())
    require(v['status'] == 'passed_synthetic99_plus261_and_independent360_audit'
        and v['original_research_payload_reads'] == v['real_optimizer_updates'] == v['real_native_steps'] == 0
        and v['environment_check_passed'], 'complete recovery synthetic evidence required')
    require(all(pin(r['path']) == r for r in v['tested_code']), 'code changed after recovery validation')
    require(all(pin(v[key]['path']) == v[key] for key in ['human_primary', 'human_audit']), 'human receipt changed')
    human = json.loads(Path(v['human_audit']['path']).read_text())
    primary = json.loads(Path(v['human_primary']['path']).read_text())
    require(human['status'] == 'passed_independent99_plus261_source_ABC360_audit'
        and human['merged_episodes'] == 360 and human['historical_read_only_episodes'] == 99
        and human['new_episodes'] == 261 and human['actual_new_operations']['native_steps'] == 79605
        and human['actual_new_operations']['optimizer_updates'] == 0 and human['original_research_payload_reads'] == 0
        and primary['pid'] != human['pid'] and primary['episodes'] == 261
        and human['decision']['passed'] is False and not human['validation_authorized'] and not human['heldout_authorized'],
        'actual full human recovery, fresh audit, and refusal gate required')
    for path, value in [(CONFIG, cfg), (LINEAGE, lineage), (AUTH, authority())]: durable_json(path, value)
    durable_json(CONTRACT, contract(cfg, lineage))
    deps = {r['path']: r for r in old['code_dependencies']}
    for path in [ROOT / name for name in CODE + [TEST, DOC]] + [CONFIG, LINEAGE, AUTH, CONTRACT, parent.binding_path('eval')]:
        item = pin(path); require(item['path'] not in deps or deps[item['path']] == item, 'immutable dependency conflict')
        deps[item['path']] = item
    durable_json(BINDING, dict(status='bound_recovery_before_payload_SHA_or_reads', config=pin(CONFIG), lineage=pin(LINEAGE),
        contract=pin(CONTRACT), authorization=pin(AUTH), parent_binding=cfg['parent_binding'],
        code_dependencies=[deps[k] for k in sorted(deps)], validation=validation,
        metadata_provenance=[pin(INSPECTION), pin(INVENTORY), lineage['interrupted_journal']],
        research_payload_reads_before_binding=0, research_payload_SHA_before_binding=0))
    preflight(BINDING); return BINDING


def preflight(binding):
    require(Path(binding).resolve() == BINDING, 'fixed recovery binding required')
    expected, lineage, old = metadata()
    b = json.loads(BINDING.read_text()); cfg = json.loads(CONFIG.read_text())
    require(cfg == expected and json.loads(LINEAGE.read_text()) == lineage, 'recovery scope changed')
    require(b['status'] == 'bound_recovery_before_payload_SHA_or_reads'
        and b['config'] == pin(CONFIG) and b['lineage'] == pin(LINEAGE)
        and b['contract'] == pin(CONTRACT) and json.loads(CONTRACT.read_text()) == contract(cfg, lineage)
        and b['authorization'] == pin(AUTH) and json.loads(AUTH.read_text()) == authority()
        and b['parent_binding'] == cfg['parent_binding'], 'recovery authority/contract changed')
    require(b['research_payload_reads_before_binding'] == b['research_payload_SHA_before_binding'] == 0, 'premature payload access')
    require(b['metadata_provenance'] == [pin(INSPECTION), pin(INVENTORY), lineage['interrupted_journal']], 'reboot provenance changed')
    for item in b['code_dependencies'] + b['validation']:
        require(pin(item['path']) == item, 'recovery dependency changed: ' + item['path'])
    closure = {r['path']: r['sha256'] for r in b['code_dependencies']}
    require({r['path']: r['sha256'] for r in old['code_dependencies']}.items() <= closure.items(), 'parent closure lost')
    for path in [ROOT / n for n in CODE + [TEST, DOC]] + [CONFIG, LINEAGE, CONTRACT, AUTH, parent.binding_path('eval')]:
        require(closure.get(str(path)) == pin(path)['sha256'], 'unbound recovery component')
    return cfg, lineage, b


def claim(cfg, binding):
    output = Path(cfg['output']); output.mkdir(parents=True, exist_ok=False)
    fsync_directory(output.parent)
    durable_json(output / 'eval-started.json', dict(stage='recovery_eval', binding=binding,
        pid=os.getpid(), no_automatic_retry=True))
