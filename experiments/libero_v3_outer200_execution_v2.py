"""New-seed replication admission; reuse immutable constant-generator compute."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
from pathlib import Path

from experiments import libero_v3_outer200_protocol as science
from experiments import libero_v3_context_free_abc_execution as base

ROOT, require, pin = science.ROOT, science.require, science.pin
ARMS, SEEDS = list(science.ARMS), list(science.SEEDS)
LOG = ROOT / 'logs/libero-v3-outer200-execution-20261127-v3'
BINDING = ROOT / 'configs/libero-v3-outer200-train-binding_v2.json'
CONTRACT = ROOT / 'configs/libero-v3-outer200-execution-contract_v2.json'
AUTH = ROOT / 'configs/libero-v3-outer200-train-authorization_v2.json'
CODE = ['experiments/libero_v3_outer200_execution_v2.py',
    'experiments/run_libero_v3_outer200_v2.py',
    'experiments/audit_libero_v3_outer200_v2.py',
    'experiments/execute_libero_v3_outer200_v2.py']
TEST = 'tests/test_libero_v3_outer200_execution_v2.py'
DOC = 'docs/libero-v3-outer200-execution-contract-v2-2026-11-27.md'
TRAIN_STATUS = 'complete_outer200_training_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_outer200_training_audit'
COMPLETE_STATUS = 'complete_independently_audited_outer200_training'
SYNTHETIC_ROOT = ROOT / 'logs/libero-v3-outer200-execution-20261127-v2/human'
VERIFIED_HUMAN_AUDIT = LOG / 'verified-human-audit.json'
VALIDATION_NAMES = frozenset(['tests-final.log','tests-final.xml','tests-related.log','tests-related.xml',
    'tests-final-bound.log','tests-final-bound.xml',
    'environment.log','compile.log','verification.json','core-equivalence.json',
    'verified-human-audit.json','fresh-audit.log','binding-v1-rejection.json'])
SYNTHETIC_LINEAGE_CODE = ['experiments/libero_v3_outer200_execution.py','experiments/run_libero_v3_outer200.py',
    'experiments/audit_libero_v3_outer200.py','experiments/execute_libero_v3_outer200.py',
    'tests/test_libero_v3_outer200_execution.py','docs/libero-v3-outer200-execution-contract-2026-11-27.md']
declared_inputs = base.declared_inputs
tensor_hash, frozen_hash, cpu_copy = base.tensor_hash, base.frozen_hash, base.cpu_copy
json_hash, checked_pin, runtime = base.json_hash, base.checked_pin, base.runtime
durable_json, fsync_directory = base.durable_json, base.fsync_directory
save_checkpoint, load_checkpoint, policy_state, claim = base.save_checkpoint, base.load_checkpoint, base.policy_state, base.claim


def caps(cfg):
    value = base.caps(cfg)
    value.update(source_outer=2400, source_data_gradients=19200, identity_pullbacks=9600,
        source_inner=4800, source_forward=19200, spatial_readout=56400, frozen_checks=24052,
        telemetry_tasks=9600, telemetry_updates=2400, telemetry_norms=19200,
        telemetry_norms_B=4800, telemetry_norms_C=14400,
        telemetry_norm_coordinates=cfg['outer_200']['telemetry']['extra_gradient_coordinate_visits'],
        telemetry_support_clips=4800, telemetry_outer_clips=2400)
    return value


class BudgetLedger(base.BudgetLedger):
    def __init__(self, cfg):
        from experiments.libero_formal_execution import Ledger
        self.cfg = cfg
        Ledger.__init__(self, caps(cfg), seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


def same_json(left, right):
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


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
        self.events.append(dict(event='source200_complete', probe=self.probe, seed=seed, arm=arm))

    def target_complete(self, seed, arm, updates):
        super().target_complete(seed, arm, updates)
        self.events.append(dict(event='target500_complete', probe=self.probe, seed=seed, arm=arm))


def checkpoint_paths(cfg):
    return [Path(cfg['checkpoints']) / f'{kind}-{probe}-{seed}-{arm}-last{steps}.pt'
        for kind, steps, arms in [('source', 200, ARMS[1:]), ('target', 500, ARMS)]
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
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.clipping_totals = {}

    @contextmanager
    def scope(self, kind, **identity):
        check_seed(identity.get('seed'))
        require(type(identity.get('probe')) is int and identity['probe'] in (0, 1), 'typed source probe')
        require(kind in ('source', 'target') and identity.get('arm') in (ARMS[1:] if kind == 'source' else ARMS),
            'source learned arms or target ABC only')
        if kind == 'source':
            require(type(identity.get('update')) is int and 0 <= identity['update'] < 200, 'source update0..199 only')
        self.task_rows, self.outer_clip, self.telemetry_committed = [], None, False
        before = self.ledger.counts['source_outer']['completed']
        if kind == 'source':
            self.ledger.begin('telemetry_updates')
        with super().scope(kind, **identity):
            yield
            if kind == 'source' and self.ledger.counts['source_outer']['completed'] > before:
                require(self.telemetry_committed, 'source Adam lacks checked telemetry')

    def register(self, model):
        result = super().register(model)
        if self.active['kind'] == 'source':
            self.ledger.begin('telemetry_tasks')
            self.temp.update(observed_losses=[], observed_norms={}, support_clip=None, task_recorded=False)
        return result

    def record_task(self, receipt):
        require(self.active and self.active['kind'] == 'source' and self.temp.get('pulled')
            and not self.temp['task_recorded'], 'task telemetry after observed identity only')
        losses, norms, clip = self.temp['observed_losses'], self.temp['observed_norms'], self.temp['support_clip']
        is_B = self.active['arm'] == ARMS[1]
        require(len(losses) == 2 and set(norms) == ({'query'} if is_B else {'support','query','task'}),
            'exact observed source telemetry required')
        require((clip is not None) == is_B, 'support clipping applied only in B')
        expected = dict(task_id=self.temp['task'], support_loss=losses[0], query_loss=losses[1],
            support_gradient_norm=clip[0] if is_B else norms['support'], query_gradient_norm=norms['query'],
            task_gradient_norm=norms['query'] if is_B else norms['task'], support_clip_applied=is_B,
            support_clip_scale=clip[1] if is_B else None, support_clip_triggered=is_B and clip[1] < 1.)
        require(same_json(receipt['telemetry'], expected)
            and receipt['support_loss'] == losses[0] and receipt['query_loss'] == losses[1],
            'task receipt differs from observed losses/norms/clipping')
        self.task_rows.append(expected)
        self.temp['task_recorded'] = True
        self.ledger.finish('telemetry_tasks')

    def commit_telemetry(self, receipt):
        require(self.active and self.active['kind'] == 'source' and not self.telemetry_committed
            and len(self.task_rows) == 4 and self.outer_clip is not None, 'complete telemetry before commit')
        identity = tuple(self.active[k] for k in ['probe','seed','arm'])
        counts = self.clipping_totals.setdefault(identity, dict(support_events=0, support_clipped=0, outer_events=0, outer_clipped=0))
        require(counts['outer_events'] == self.active['update'], 'ordered per-model telemetry updates')
        counts['support_events'] += sum(r['support_clip_applied'] for r in self.task_rows)
        counts['support_clipped'] += sum(r['support_clip_triggered'] for r in self.task_rows)
        counts['outer_events'] += 1
        norm, scale = self.outer_clip
        counts['outer_clipped'] += int(scale < 1.)
        expected = dict(tasks=self.task_rows, preclip_mean_gradient_norm=norm, outer_clip_scale=scale,
            outer_clip_triggered=scale < 1., task_gradient_rms_dispersion=math.sqrt(max(0.,
                sum(r['task_gradient_norm']**2 for r in self.task_rows)/4 - norm**2)),
            extra_gradient_norm_reductions=4 if self.active['arm'] == ARMS[1] else 12,
            cumulative_clipping=dict(counts), support_clipping_frequency=counts['support_clipped']/counts['support_events'] if counts['support_events'] else None,
            outer_clipping_frequency=counts['outer_clipped']/counts['outer_events'])
        require(same_json(receipt['telemetry'], expected) and receipt['outer_gradient_norm'] == norm,
            'update receipt differs from observed telemetry')
        self.ledger.finish('telemetry_updates')
        self.telemetry_committed = True

    @contextmanager
    def installed(self):
        import torch
        from src.algorithms import libero_bc_fomaml_context_free_outer200 as learning
        old_loss, old_extra, old_clip = learning.bc_loss_v3, learning.ContextFreeOuter200Learner._extra_norm, learning.clip_with_telemetry
        def loss(model, batch):
            require(self.active and self.active['kind'] == 'source' and self.temp is not None
                and model is self.temp['model'] and len(self.temp['observed_losses']) == self.temp['calls'] < 2,
                'only existing source support/query loss calls')
            value = old_loss(model, batch)
            scalar = float(value.detach())
            require(math.isfinite(scalar) and scalar >= 0, 'finite observed source loss')
            self.temp['observed_losses'].append(scalar)
            return value
        def extra(learner, values):
            require(self.active and self.active['kind'] == 'source' and self.temp is not None
                and not self.temp.get('pulled'), 'telemetry norm outside source task')
            is_B = self.active['arm'] == ARMS[1]
            order = ['query'] if is_B else ['support','query','task']
            norms = self.temp['observed_norms']
            require(len(norms) < len(order), 'extra task norm')
            role = order[len(norms)]
            require(self.temp['calls'] == (1 if role == 'support' else 2), 'norm phase differs')
            require(len(values) == len(self.temp['params']) and all(g.shape == p.shape and g.dtype == p.dtype
                and not g.requires_grad for g,p in zip(values,self.temp['params'])), 'detached norm route')
            n = sum(g.numel() for g in values)
            require(n == self.profile['policy_parameters'], 'norm coordinates')
            key = 'telemetry_norms_B' if is_B else 'telemetry_norms_C'
            for k, amount in [('telemetry_norms',1),(key,1),('telemetry_norm_coordinates',n)]:self.ledger.begin(k,amount)
            value = old_extra(learner, values)
            require(type(value) is float and math.isfinite(value) and value >= 0, 'finite observed norm')
            norms[role] = value
            for k, amount in [('telemetry_norms',1),(key,1),('telemetry_norm_coordinates',n)]:self.ledger.finish(k,amount)
            return value
        def clip(values, limit):
            require(self.active and self.active['kind'] == 'source' and limit == 1. and self.temp is not None,
                'clipping outside admitted source')
            support = self.temp['calls'] == 1 and not self.temp.get('pulled')
            if support:
                require(self.active['arm'] == ARMS[1] and self.temp['support_clip'] is None, 'only one B support clip')
            else:
                require(self.source_tasks == len(self.task_rows) == 4 and self.outer_clip is None, 'one outer clip after4 checked tasks')
            key = 'telemetry_support_clips' if support else 'telemetry_outer_clips'
            self.ledger.begin(key)
            value, norm, scale = old_clip(values, limit)
            require(type(norm) is type(scale) is float and math.isfinite(norm) and norm >= 0 and 0 < scale <= 1., 'finite clip observation')
            if support:self.temp['support_clip'] = (norm, scale)
            else:self.outer_clip = (norm, scale)
            self.ledger.finish(key)
            return value, norm, scale
        learning.bc_loss_v3, learning.ContextFreeOuter200Learner._extra_norm, learning.clip_with_telemetry = loss, extra, clip
        try:
            with super().installed():yield self
        finally:
            learning.bc_loss_v3, learning.ContextFreeOuter200Learner._extra_norm, learning.clip_with_telemetry = old_loss, old_extra, old_clip


def contract(cfg):
    value = base.contract(cfg)
    value.update(kind='context_free_outer200_training_execution_v1',
        science=pin(science.CONFIG), scientific_freeze=pin(science.FREEZE), actual_training_seeds=SEEDS,
        compatibility_slots='phase/decision metadata only; never model initialization or sampling',
        historical_checkpoint_or_result_substitution=False, source_campaigns=1)
    value.update(train_caps=caps(cfg),fold_barrier='all6 source200 before probe support SHA/open; probe query sealed forever',
        identity_initialization='target initial state equals source template last200 or fixed A',
        telemetry=cfg['outer_200']['telemetry'],telemetry_scale_check_abs_tolerance=4*2**-23,
        telemetry_flags_and_counts='exact; scalar checks never relax result gate or weight hashes')
    return value


def authority(cfg):
    return dict(authority='Current user: outer200 execution adaptation, persistent synthetic pipeline and training binding only; no real launch',
        science=pin(science.CONFIG), contract=pin(CONTRACT), binding_preparation_only=True,
        real_launch_requires_next_explicit_command=True, training_payload_scope=declared_inputs(cfg),
        probe_query_allowed=False, initial_bank_allowed=False, environment_allowed=False,
        validation_allowed=False, heldout_allowed=False, qualification_allowed=False)


def verify_synthetic_metadata(proof):
    expected = {'human_audit': VERIFIED_HUMAN_AUDIT,
        'human_primary': SYNTHETIC_ROOT / 'output/train/training.json', 'human_config': SYNTHETIC_ROOT / 'config.json'}
    for key, path in expected.items():
        require(Path(proof[key]['path']).resolve() == path, 'only current durable synthetic metadata may be verified')
    for key in expected:
        require(pin(proof[key]['path']) == proof[key], 'durable synthetic evidence changed: ' + key)
    cfg = json.loads(Path(proof['human_config']['path']).read_text())
    require(cfg['seeds'] == SEEDS and all(type(seed) is int for seed in cfg['seeds']), 'synthetic flow used wrong seed cohort')
    require(all(Path(cfg[key]).resolve() == SYNTHETIC_ROOT / name
        for key, name in [('output', 'output'), ('checkpoints', 'checkpoints'), ('data_root', 'input')]),
        'synthetic namespaces must remain inside current durable fixture')
    raw = json.loads(Path(proof['human_primary']['path']).read_text())
    wanted = [(probe, seed, arm) for probe in (0, 1) for seed in SEEDS for arm in ARMS]
    require([(r['probe'], r['seed'], r['arm']) for r in raw['targets']] == wanted,
        'synthetic target identities are not the actual new18')
    require([(r['probe'],r['seed'],r['arm']) for r in raw['sources']]
        == [(p,s,a) for p in (0,1) for s in SEEDS for a in ARMS[1:]], 'synthetic12 source identities')
    require(all(r['updates']==200 and len(r['history'])==200 and Path(r['checkpoint']['path']).name
        == f"source-{r['probe']}-{r['seed']}-{r['arm']}-last200.pt" for r in raw['sources']), 'synthetic last200 endpoints')


def preflight(binding=BINDING):
    cfg, freeze = science.validate_freeze()
    require(Path(binding).resolve() == BINDING, 'only this replication train binding')
    value = json.loads(BINDING.read_text())
    require(value['status'] == 'bound_outer200_training_before_payload'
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
        require(Path(item['path']).parent == LOG and Path(item['path']).name in VALIDATION_NAMES,
            'current execution validation only')
    for item in value['code_dependencies'] + value['validation']:
        require(pin(item['path']) == item, 'execution dependency changed: ' + item['path'])
    proof = next((x for x in value['validation'] if Path(x['path']).name == 'verification.json'), None)
    require(proof is not None, 'synthetic proof missing')
    verify_synthetic_metadata(json.loads(Path(proof['path']).read_text()))
    closure = {x['path']: x['sha256'] for x in value['code_dependencies']}
    require({x['path']: x['sha256'] for x in freeze['dependencies']}.items() <= closure.items(), 'science closure missing')
    for path in [ROOT / n for n in CODE + [TEST, DOC] + SYNTHETIC_LINEAGE_CODE] + [science.FREEZE, CONTRACT, AUTH]:
        require(closure.get(str(path)) == pin(path)['sha256'], 'execution component unbound')
    return cfg, value
