"""Authorized full restart: immutable source200 compute, new paths/watchdog."""
from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path

from experiments import libero_v3_outer200_execution_v2 as parent
from experiments.libero_v3_outer200_execution_v2 import (
    ROOT, require, pin, science, ARMS, SEEDS, TRAIN_STATUS, AUDIT_STATUS, COMPLETE_STATUS,
    declared_inputs, tensor_hash, frozen_hash, cpu_copy, json_hash, checked_pin, runtime,
    durable_json, fsync_directory, save_checkpoint, load_checkpoint, policy_state, claim,
    caps, BudgetLedger, FoldAccess, PayloadGate, ComputeMonitor, check_seed,
)

LOG = ROOT / 'logs/libero-v3-outer200-recovery-preparation-20261127-v1'
BINDING = ROOT / 'configs/libero-v3-outer200-train-binding_v3.json'
CONTRACT = ROOT / 'configs/libero-v3-outer200-execution-contract_v3.json'
AUTH = ROOT / 'configs/libero-v3-outer200-train-authorization_v3.json'
RECOVERY = ROOT / 'configs/libero-v3-outer200-recovery_v1.json'
OUTPUT = ROOT / 'results/libero-v3-outer200-20261127-v2'
CHECKPOINTS = ROOT / 'checkpoints/libero-v3-outer200-20261127-v2'
CODE = ['experiments/libero_v3_outer200_execution_v3.py',
        'experiments/run_libero_v3_outer200_v3.py',
        'experiments/audit_libero_v3_outer200_v3.py',
        'experiments/execute_libero_v3_outer200_v3.py',
        'experiments/libero_process_watchdog_v2.py']
TEST = 'tests/test_libero_v3_outer200_recovery.py'
DOC = 'docs/libero-v3-outer200-recovery-contract-2026-11-27.md'
WATCHDOG_TEST = 'tests/test_libero_process_watchdog_v2.py'
LINEAGE = [ROOT / name for name in [
    'docs/libero-v3-outer200-training-stop-2026-11-27.md',
    'docs/evidence/libero-v3-outer200-training-stop-2026-11-27.json',
    'results/libero-v3-outer200-20261127-v1/train-started.json',
    'results/libero-v3-outer200-20261127-v1/train/progress.json',
    'logs/libero-v3-outer200-training-20261127-v1/stopped.json',
    'logs/libero-v3-outer200-training-preflight-20261127-v1/console.log']]
VALIDATION_NAMES = frozenset(['tests.log', 'tests.xml', 'environment.log', 'compile.log',
    'verification.json', 'core-equivalence.json', 'fresh-human-audit.json', 'fresh-audit.log'])


def effective_config(original):
    cfg = deepcopy(original)
    cfg.update(output=str(OUTPUT), checkpoints=str(CHECKPOINTS))
    require({k for k in cfg if cfg[k] != original[k]} == {'output', 'checkpoints'},
            'only storage paths may change in this restart')
    return cfg


def recovery_manifest(original):
    progress = json.loads(LINEAGE[3].read_text())
    stopped = json.loads(LINEAGE[4].read_text())
    require(progress['status'] == 'update_completed'
        and progress['completed_update_records'] == 528
        and progress['ledger']['counts']['target_updates']['completed'] == 0
        and stopped['status'] == 'stopped_no_retry', 'original stopped lineage differs')
    cfg = effective_config(original)
    return dict(status='authorized_full_restart_before_payload', authority='Current user: 重跑',
        original_binding=pin(parent.BINDING), science=pin(science.CONFIG),
        original_output=original['output'], original_checkpoints=original['checkpoints'],
        output=cfg['output'], checkpoints=cfg['checkpoints'], lineage=[pin(p) for p in LINEAGE],
        last_old_durable_source_updates=528, old_counts_independently_final=False,
        additional_source_updates=2400, additional_target_updates=9000,
        old_expenditure_retained_separately=True, reuse_partial_checkpoints=False,
        changes=['supervisor proc enumeration/cleanup', 'new output/checkpoint namespaces'],
        research_hyperparameters_changed=False, initial_reads=0, native_steps=0,
        automatic_retry=False, validation_unlocked=False, heldout_unlocked=False)


def core_equivalence():
    records = []
    for kind in ['run', 'audit']:
        old = ROOT / f'experiments/{kind}_libero_v3_outer200_v2.py'
        new = ROOT / f'experiments/{kind}_libero_v3_outer200_v3.py'
        trees = [ast.parse(p.read_text()) for p in [old, new]]
        for node in ast.walk(trees[1]):
            if isinstance(node, ast.ImportFrom):
                if node.module == 'experiments.run_libero_v3_outer200_v3':
                    node.module = 'experiments.run_libero_v3_outer200_v2'
                if node.module == 'experiments':
                    for alias in node.names:
                        if alias.name == 'libero_v3_outer200_execution_v3':
                            alias.name = 'libero_v3_outer200_execution_v2'
        require(ast.dump(trees[0]) == ast.dump(trees[1]), 'training/audit code changed beyond versioned imports')
        records.append(dict(old=pin(old), new=pin(new), all_statements_except_versioned_imports_identical=True))
    return records


def contract(cfg):
    value = parent.contract(cfg)
    value.update(kind='context_free_outer200_authorized_full_restart_v3',
        recovery=pin(RECOVERY), output=cfg['output'], checkpoints=cfg['checkpoints'],
        preparation_only=False, user_real_training_authorized=True,
        previous_attempt='read-only lineage; no checkpoint reuse; expenses retained',
        watchdog='experiments.libero_process_watchdog_v2.launch')
    return value


def authority(cfg):
    return dict(authority='Current user: 重跑', contract=pin(CONTRACT), recovery=pin(RECOVERY),
        real_training_allowed=True, additional_source_updates=2400, target_updates=9000,
        payload_scope=declared_inputs(cfg), probe_query_allowed=False,
        initial_bank_allowed=False, environment_allowed=False, evaluation_allowed=False,
        validation_allowed=False, heldout_allowed=False, qualification_allowed=False)


def validation_pins(paths):
    require(len(paths) == len(VALIDATION_NAMES)
        and {Path(p).name for p in paths} == VALIDATION_NAMES,
        'exact immutable recovery validation files required')
    require(all(Path(p).resolve().parent == LOG for p in paths), 'current recovery validation directory only')
    return [pin(p) for p in paths]


def verify_validation(items):
    require(validation_pins([r['path'] for r in items]) == items, 'recovery validation changed')
    proof = json.loads((LOG / 'verification.json').read_text())
    require(proof['status'] == 'passed_zero_payload_outer200_recovery_validation'
        and all(type(proof[k]) is int and proof[k] == 0 for k in
            ['research_payload_reads', 'research_payload_SHA', 'real_optimizer_updates', 'real_native_steps']),
        'zero-research recovery verification required')
    paths = [ROOT/n for n in CODE + [TEST, DOC, WATCHDOG_TEST]]
    require(proof['tested_code'] == [pin(p) for p in paths], 'recovery code changed after testing')
    require(json.loads((LOG/'core-equivalence.json').read_text()) == core_equivalence(), 'core equivalence differs')
    human = json.loads((LOG/'fresh-human-audit.json').read_text())
    require(human['status'] == AUDIT_STATUS and human['pid'] != human['primary_pid']
        and human['source_checkpoint_count'] == 12 and human['target_checkpoint_count'] == 18
        and human['identity_initializations_verified'] == 18
        and human['actual_operations']['source_outer'] == 2400
        and human['actual_operations']['target_updates'] == 9000
        and human['actual_operations']['telemetry_updates'] == 2400
        and human['original_research_payload_reads'] == human['original_research_payload_SHA'] == 0
        and human['decision']['passed'] is False, 'complete immutable human flow/fresh audit required')
    require(proof['fresh_human_audit'] == pin(LOG/'fresh-human-audit.json'), 'fresh audit provenance differs')


def preflight(binding=BINDING):
    require(Path(binding).resolve() == BINDING, 'only v3 full-restart binding')
    original, prior = parent.preflight(parent.BINDING)
    cfg = effective_config(original)
    require(json.loads(RECOVERY.read_text()) == recovery_manifest(original), 'restart manifest changed')
    value = json.loads(BINDING.read_text())
    require(value['status'] == 'bound_outer200_authorized_full_restart_before_payload'
        and value['science'] == pin(science.CONFIG)
        and value['scientific_freeze'] == pin(science.FREEZE)
        and value['parent_binding'] == pin(parent.BINDING)
        and value['recovery'] == pin(RECOVERY)
        and value['contract'] == pin(CONTRACT) and json.loads(CONTRACT.read_text()) == contract(cfg)
        and value['authorization'] == pin(AUTH) and json.loads(AUTH.read_text()) == authority(cfg),
        'full-restart binding/contract/authority differs')
    require(value['declared_inputs'] == declared_inputs(cfg)
        and value['payload_reads_before_binding'] == value['payload_SHA_before_binding'] == 0,
        'restart cannot enlarge payload scope or read it before binding')
    for item in value['code_dependencies']:
        require(science.parent.old.is_code_or_definition_path(item['path']), 'raw payload in dependency closure')
        require(pin(item['path']) == item, 'restart dependency changed: '+item['path'])
    closure = {r['path']: r['sha256'] for r in value['code_dependencies']}
    require({r['path']: r['sha256'] for r in prior['code_dependencies']}.items() <= closure.items(),
        'complete original execution/scientific closure required')
    for path in [ROOT/n for n in CODE + [TEST, DOC, WATCHDOG_TEST]] + [RECOVERY, CONTRACT, AUTH, parent.BINDING]:
        require(closure.get(str(path)) == pin(path)['sha256'], 'restart component unbound')
    verify_validation(value['validation'])
    return cfg, value
