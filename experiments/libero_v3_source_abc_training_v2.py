"""Versioned Step3 restriction: probe query stays sealed throughout training.

The v1 science/code/binding remain immutable. Only a last500 descriptive query
pass is removed; source objectives, initialization, batches and updates remain.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from experiments import libero_v3_source_abc_execution as base
from experiments.libero_formal_execution import Ledger

ROOT, require, pin, write_new = base.ROOT, base.require, base.pin, base.write_new
science, ARMS, SEEDS = base.science, base.ARMS, base.SEEDS
CONFIG = ROOT / 'configs/libero-v3-source-abc-no-probe-query_v2.json'
CONTRACT = ROOT / 'configs/libero-v3-source-abc-execution-contract_v2.json'
PARENT = base.binding_path('train')
CODE = ['experiments/libero_v3_source_abc_training_v2.py', 'experiments/run_libero_v3_source_abc_train_v2.py',
    'experiments/audit_libero_v3_source_abc_train_v2.py', 'experiments/execute_libero_v3_source_abc_train_v2.py',
    'experiments/run_libero_v3_source_abc_eval_v2.py', 'experiments/audit_libero_v3_source_abc_eval_v2.py']
TEST = 'tests/test_libero_v3_source_abc_training_v2.py'
DOC = 'docs/libero-v3-source-abc-step3-no-probe-query-2026-11-23.md'
LOG = ROOT / 'logs/libero-v3-source-abc-step3-20261123-v2'
TRAIN_STATUS = 'complete_source_ABC_training_no_probe_query_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_v3_ABC_training_no_probe_query_audit'
COMPLETE_STATUS = 'complete_independently_audited_v3_ABC_training_no_probe_query'


def make_config():
    cfg, _ = science.validate_freeze()
    cfg = deepcopy(cfg)
    cfg.update(version=2, status='source_training_authorized_probe_query_sealed', execution_authorized=True,
        parent_science=pin(science.CONFIG), parent_training_binding=pin(PARENT),
        probe_query_role='sealed_for_the_entire_training_stage_in_each_fold',
        revision_reason='Step3 user restriction supersedes v1 optional probe-query description',
        output=str(ROOT / 'results/libero-v3-source-abc-no-probe-query-20261123-v2'),
        checkpoints=str(ROOT / 'checkpoints/libero-v3-source-abc-no-probe-query-20261123-v2'))
    cfg['budgets'].update(target_query_forwards_max=0, policy_forwards_training_and_query_max=13800,
        spatial_readout_calls_training_and_query_max=27600, window_cache_constructions_max=18,
        dataset_items_max=18*1024, hdf5_slice_calls_max=18*1024*5, hdf5_opens_max=36,
        frozen_encoder_calls_cache_max=18*128*2, frozen_encoder_image_rows_cache_max=18*1024*10*2,
        feature_cache_payload_bytes_per_fold_max=9*1024*10*2*512*4*4*4)
    return cfg


def caps(cfg, stage):
    values = base.caps(cfg, stage)
    if stage == 'train':values.update(query_forward=0, window_cache=18, hdf5_opens=36)
    return values


class BudgetLedger(base.BudgetLedger):
    def __init__(self, cfg, stage):
        self.cfg = cfg
        Ledger.__init__(self, caps(cfg, stage), seconds=cfg['runtime'][
            'training_and_cache_wall_seconds_max' if stage == 'train' else 'closed_loop_wall_seconds_max'])


class FoldAccess(base.FoldAccess):
    def admit(self, task, role):
        require(not (task == self.probe and role == 'meta_query'), 'probe query sealed throughout Step3')
        return super().admit(task, role)


def binding_path(stage):
    require(stage in ['train', 'eval'], 'source stages only')
    return ROOT / f'configs/libero-v3-source-abc-{stage}-binding_v2.json'


def contract(cfg):
    return dict(kind='v3_source_ABC_no_probe_query_execution_contract_v2', config=pin(CONFIG),
        parent_binding=pin(PARENT), immutable_science=pin(science.CONFIG),
        change='probe query cache/readout removed; no new optimization, input or hyperparameter',
        probe_query_reads=0, probe_query_forwards=0, source_other_task_meta_query_for_training=True,
        fold_scope='task0/1 query can be source feedback only in the opposite fold',
        container_SHA='whole-container byte provenance only; query rows are not indexed or numerically decoded in probe fold',
        train_caps=caps(cfg, 'train'), eval_caps=caps(cfg, 'eval'), declared_inputs=base.declared_inputs(cfg),
        target_initializer='CPU G_omega(z) then copy Policy to GPU0 before first forward',
        source_before_probe='all6 B/C generators complete50 before probe support SHA/open/slice/encode',
        initial_reads_during_training=0, native_steps_during_training=0, no_retry=True,
        independent_audit=dict(fresh_CPU=True, source_HDF5_reads=0, model_forwards=0, gradients=0,
            optimizer_updates=0, checkpoint_reads=30, public_weight_loads=1, numerical_gradient_reexecution=False),
        evaluation='binding preparation after actual training audit only; no360 episodes in Step3',
        validation_authorized=False, heldout_authorized=False, qualification_authorized=False)


def authorization(cfg, stage):
    return dict(stage=stage, config=pin(CONFIG), parent_binding=pin(PARENT), contract=pin(CONTRACT),
        authority='Step3 user instruction: source training plus CPU audit; prepare eval binding only',
        training_execution_authorized=stage == 'train', evaluation_binding_preparation_only=stage == 'eval',
        tasks=science.SOURCES if stage == 'train' else [0, 1], physical_gpu=0, caps=caps(cfg, stage),
        probe_query_reads=0, initial_rows=[] if stage == 'train' else list(range(20)),
        validation_authorized=False, heldout_authorized=False, qualification_authorized=False, no_retry=True)


def preflight(binding, stage):
    _, old = base.preflight(science.CONFIG, PARENT, 'train')
    cfg = json.loads(CONFIG.read_text())
    require(cfg == make_config(), 'v2 restriction or inherited science changed')
    b = json.loads(Path(binding).read_text())
    require(Path(binding).resolve() == binding_path(stage) and b['stage'] == stage
        and b['status'] == 'bound_before_no_probe_query_source_payload'
        and b['config'] == pin(CONFIG) and b['parent_binding'] == pin(PARENT), 'v2 binding required')
    require(b['contract'] == pin(CONTRACT) and json.loads(CONTRACT.read_text()) == contract(cfg), 'v2 contract changed')
    require(b['declared_inputs'] == base.declared_inputs(cfg), 'source declarations changed')
    require(b['payload_reads_before_binding'] == b['payload_SHA_before_binding'] == 0, 'binding preparation read research payload')
    for item in b['code_dependencies']:
        require(science.is_code_or_definition_path(item['path']), 'code closure cannot open result/data artifacts')
    for item in b['validation']:
        require(Path(item['path']).parent == LOG and Path(item['path']).suffix in ['.json', '.log', '.xml'], 'current validation only')
    for item in b['code_dependencies'] + b['validation']:
        require(pin(item['path']) == item, 'v2 dependency changed: ' + item['path'])
    closure = {r['path']: r['sha256'] for r in b['code_dependencies']}
    require({r['path']: r['sha256'] for r in old['code_dependencies']}.items() <= closure.items(), 'immutable Step2 closure missing')
    for name in CODE + [TEST, DOC]:require(closure.get(str(ROOT / name)) == pin(ROOT / name)['sha256'], 'v2 component unbound')
    auth = b['authorization']; require(pin(auth['path']) == auth, 'v2 authorization changed')
    require(json.loads(Path(auth['path']).read_text()) == authorization(cfg, stage), 'v2 authority differs')
    if stage == 'eval':
        require(b['training_completion'] == training_receipt(cfg), 'actual independent training receipt required')
        raw = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
        require(b['target_checkpoints'] == [r['checkpoint'] for r in raw['targets']] and len(raw['targets']) == 18,
            'eval must reference all18 actual audited last500')
    return cfg, b


def training_receipt(cfg):
    root = Path(cfg['output']) / 'train'
    value = json.loads((root / 'completion.json').read_text())
    require(value == dict(status=COMPLETE_STATUS, training=pin(root / 'training.json'), audit=pin(root / 'independent-audit.json')),
        'completed actual no-query training audit required')
    audit = json.loads((root / 'independent-audit.json').read_text())
    require(audit['status'] == AUDIT_STATUS and audit['binding'] == pin(binding_path('train'))
        and audit['raw'] == value['training'] and audit['probe_query_reads'] == 0, 'valid v2 training audit required')
    return pin(root / 'completion.json')


def prepare(stage, validation):
    if binding_path(stage).exists():preflight(binding_path(stage), stage); return binding_path(stage)
    _, parent = base.preflight(science.CONFIG, PARENT, 'train')
    cfg = make_config()
    receipt = training_receipt(cfg) if stage == 'eval' else None
    require(not (Path(cfg['output']) / stage).exists() and not (Path(cfg['output']) / (stage + '-started.json')).exists(), 'no stage retry')
    proof = next((r for r in validation if Path(r['path']).name == 'verification.json'), None)
    require(proof is not None and pin(proof['path']) == proof, 'current v2 validation required')
    record = json.loads(Path(proof['path']).read_text())
    require(record['status'] == 'passed_v2_no_probe_query_human_training_and_audit'
        and record['research_payload_reads'] == 0 and record['probe_query_reads'] == 0, 'full v2 synthetic flow required')
    require(all(pin(r['path']) == r for r in record['tested_code']), 'v2 code changed after validation')
    if CONFIG.exists():require(json.loads(CONFIG.read_text()) == cfg, 'new v2 config differs')
    else:write_new(CONFIG, cfg)
    if CONTRACT.exists():require(json.loads(CONTRACT.read_text()) == contract(cfg), 'new v2 contract differs')
    else:write_new(CONTRACT, contract(cfg))
    auth = binding_path(stage).with_name(binding_path(stage).name.replace('-binding_', '-authorization_'))
    write_new(auth, authorization(cfg, stage))
    deps = {r['path']: r for r in parent['code_dependencies']}
    for path in [ROOT / n for n in CODE + [TEST, DOC]] + [PARENT, CONFIG, CONTRACT, auth]:
        item = pin(path); require(item['path'] not in deps or deps[item['path']] == item, 'parent dependency conflict')
        deps[item['path']] = item
    b = dict(status='bound_before_no_probe_query_source_payload', stage=stage, config=pin(CONFIG), parent_binding=pin(PARENT),
        contract=pin(CONTRACT), authorization=pin(auth), code_dependencies=[deps[k] for k in sorted(deps)],
        validation=validation, declared_inputs=base.declared_inputs(cfg), payload_reads_before_binding=0, payload_SHA_before_binding=0)
    if receipt:
        b['training_completion'] = receipt
        b['target_checkpoints'] = [r['checkpoint'] for r in json.loads((Path(cfg['output']) / 'train/training.json').read_text())['targets']]
    write_new(binding_path(stage), b); preflight(binding_path(stage), stage); return binding_path(stage)


# Reuse immutable guards/helpers; no historical implementation is patched.
ComputeMonitor, PayloadGate = base.ComputeMonitor, base.PayloadGate
frozen_hash, tensor_hash = base.frozen_hash, base.tensor_hash
save_checkpoint, load_checkpoint = base.save_checkpoint, base.load_checkpoint
checked_pin, cpu_copy, json_hash, runtime, claim_stage = base.checked_pin, base.cpu_copy, base.json_hash, base.runtime, base.claim_stage
