"""New-seed replication admission; reuse immutable constant-generator compute."""
from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path

from experiments import libero_v3_context_free_replication_protocol as science
from experiments import libero_v3_context_free_abc_execution as base

ROOT, require, pin = science.ROOT, science.require, science.pin
ARMS, SEEDS = list(science.ARMS), list(science.SEEDS)
LOG = ROOT / 'logs/libero-v3-context-free-replication-execution-20261126-v1'
BINDING = ROOT / 'configs/libero-v3-context-free-replication-train-binding_v1.json'
CONTRACT = ROOT / 'configs/libero-v3-context-free-replication-execution-contract_v1.json'
AUTH = ROOT / 'configs/libero-v3-context-free-replication-train-authorization_v1.json'
CODE = ['experiments/libero_v3_context_free_replication_execution.py',
    'experiments/run_libero_v3_context_free_replication.py',
    'experiments/audit_libero_v3_context_free_replication.py',
    'experiments/execute_libero_v3_context_free_replication.py']
TEST = 'tests/test_libero_v3_context_free_replication_execution.py'
DOC = 'docs/libero-v3-context-free-replication-execution-contract-2026-11-26.md'
TRAIN_STATUS = 'complete_context_free_replication_training_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_context_free_replication_training_audit'
COMPLETE_STATUS = 'complete_independently_audited_context_free_replication_training'
declared_inputs, caps, BudgetLedger = base.declared_inputs, base.caps, base.BudgetLedger
tensor_hash, frozen_hash, cpu_copy = base.tensor_hash, base.frozen_hash, base.cpu_copy
json_hash, checked_pin, runtime = base.json_hash, base.checked_pin, base.runtime
durable_json, fsync_directory = base.durable_json, base.fsync_directory
save_checkpoint, load_checkpoint, policy_state, claim = base.save_checkpoint, base.load_checkpoint, base.policy_state, base.claim


def check_seed(seed):
    require(type(seed) is int and seed in SEEDS, 'only the three actual new training seeds are admitted')


class FoldAccess(science.SourcePartitionGate):
    def __init__(self, probe, events):
        super().__init__(probe)
        self.events, self.reads = events, set()

    def admit(self, task, role):
        purpose = 'probe_adaptation' if task == self.probe else 'source_update'
        self.plan_admits(task, role, purpose)
        require((task, role) not in self.reads, 'one cache per fold/role')
        self.reads.add((task, role))
        self.events.append(dict(event='cache_admitted', probe=self.probe, task=task, role=role))

    def source_complete(self, seed, arm, updates):
        super().source_complete(seed, arm, updates)
        self.events.append(dict(event='source50_complete', probe=self.probe, seed=seed, arm=arm))

    def target_complete(self, seed, arm, updates):
        super().target_complete(seed, arm, updates)
        self.events.append(dict(event='target500_complete', probe=self.probe, seed=seed, arm=arm))


def checkpoint_paths(cfg):
    return [Path(cfg['checkpoints']) / f'{kind}-{probe}-{seed}-{arm}-last{steps}.pt'
        for kind, steps, arms in [('source', 50, ARMS[1:]), ('target', 500, ARMS)]
        for probe in (0, 1) for seed in SEEDS for arm in arms]


class PayloadGate(base.PayloadGate):
    def __init__(self, cfg, inputs, *, audit=False):
        # The immutable parent's constructor uses its old seed paths, so only
        # initialization is replaced. Its role/read/operation guards are reused.
        base.legacy.PayloadGate.__init__(self)
        self.audit, self.cache = audit, None
        self.sources = {str(Path(item['path']).resolve()): int(task) for task, item in inputs['sources'].items()}
        self.allowed = {str(Path(inputs['public_weights']['path']).resolve()): {'hash', 'load'}}
        for path in checkpoint_paths(cfg):
            self.allowed[str(path.resolve())] = {'hash', 'load'} if audit else {'write', 'hash'}


class ComputeMonitor(base.ComputeMonitor):
    @contextmanager
    def scope(self, kind, **identity):
        check_seed(identity.get('seed'))
        require(type(identity.get('probe')) is int and identity['probe'] in (0, 1), 'typed source probe')
        require(kind in ('source', 'target') and identity.get('arm') in (ARMS[1:] if kind == 'source' else ARMS),
            'source learned arms or target ABC only')
        if kind == 'source':
            require(type(identity.get('update')) is int and 0 <= identity['update'] < 50, 'source update0..49 only')
        with super().scope(kind, **identity):
            yield


def contract(cfg):
    value = base.contract(cfg)
    value.update(kind='context_free_fixed_configuration_new_seed_replication_training_execution_v1',
        science=pin(science.CONFIG), scientific_freeze=pin(science.FREEZE), actual_training_seeds=SEEDS,
        compatibility_slots='phase/decision metadata only; never model initialization or sampling',
        historical_checkpoint_or_result_substitution=False, source_campaigns=1)
    return value


def authority(cfg):
    return dict(authority='Current user: adapt new-seed execution, complete synthetic flow and establish training binding',
        science=pin(science.CONFIG), contract=pin(CONTRACT), binding_preparation_only=True,
        real_launch_requires_next_explicit_command=True, training_payload_scope=declared_inputs(cfg),
        probe_query_allowed=False, initial_bank_allowed=False, environment_allowed=False,
        validation_allowed=False, heldout_allowed=False, qualification_allowed=False)


def verify_synthetic_metadata(proof):
    expected = {'human_audit': LOG / 'human/audit.json',
        'human_primary': LOG / 'human/output/train/training.json', 'human_config': LOG / 'human/config.json'}
    for key, path in expected.items():
        require(Path(proof[key]['path']).resolve() == path, 'only current durable synthetic metadata may be verified')
    for key in expected:
        require(pin(proof[key]['path']) == proof[key], 'durable synthetic evidence changed: ' + key)
    cfg = json.loads(Path(proof['human_config']['path']).read_text())
    require(cfg['seeds'] == SEEDS and all(type(seed) is int for seed in cfg['seeds']), 'synthetic flow used wrong seed cohort')
    require(all(Path(cfg[key]).resolve() == LOG / ('human/' + name)
        for key, name in [('output', 'output'), ('checkpoints', 'checkpoints'), ('data_root', 'input')]),
        'synthetic namespaces must remain inside current durable fixture')
    raw = json.loads(Path(proof['human_primary']['path']).read_text())
    wanted = [(probe, seed, arm) for probe in (0, 1) for seed in SEEDS for arm in ARMS]
    require([(r['probe'], r['seed'], r['arm']) for r in raw['targets']] == wanted,
        'synthetic target identities are not the actual new18')


def preflight(binding=BINDING):
    cfg, freeze = science.validate_freeze()
    require(Path(binding).resolve() == BINDING, 'only this replication train binding')
    value = json.loads(BINDING.read_text())
    require(value['status'] == 'bound_context_free_replication_training_before_payload'
        and value['science'] == pin(science.CONFIG) and value['scientific_freeze'] == pin(science.FREEZE)
        and value['contract'] == pin(CONTRACT) and json.loads(CONTRACT.read_text()) == contract(cfg),
        'replication binding/contract changed')
    require(value['authorization'] == pin(AUTH) and json.loads(AUTH.read_text()) == authority(cfg),
        'preparation authority changed')
    require(value['declared_inputs'] == declared_inputs(cfg)
        and value['payload_reads_before_binding'] == value['payload_SHA_before_binding'] == 0, 'premature payload access')
    for item in value['code_dependencies']:
        require(science.parent.old.is_code_or_definition_path(item['path']), 'raw research in code closure')
    for item in value['validation']:
        require(Path(item['path']).parent == LOG and Path(item['path']).suffix in ('.log', '.xml', '.json'),
            'current execution validation only')
    for item in value['code_dependencies'] + value['validation']:
        require(pin(item['path']) == item, 'execution dependency changed: ' + item['path'])
    proof = next((x for x in value['validation'] if Path(x['path']).name == 'verification.json'), None)
    require(proof is not None, 'synthetic proof missing')
    verify_synthetic_metadata(json.loads(Path(proof['path']).read_text()))
    closure = {x['path']: x['sha256'] for x in value['code_dependencies']}
    require({x['path']: x['sha256'] for x in freeze['dependencies']}.items() <= closure.items(), 'science closure missing')
    for path in [ROOT / n for n in CODE + [TEST, DOC]] + [science.FREEZE, CONTRACT, AUTH]:
        require(closure.get(str(path)) == pin(path)['sha256'], 'execution component unbound')
    return cfg, value
