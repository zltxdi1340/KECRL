"""Typed K1/K5 source-development protocol, with no research read authority."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import torch

from src.algorithms.libero_bc_fomaml_inner_horizon_v1 import (
    ARMS, A, B1, B5, C, INNER_STEPS,
)

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'configs/libero-v3-outer200-science_v1.json'
CONFIG = ROOT / 'configs/libero-v3-inner-horizon-science_v1.json'
SEEDS = (2026120101, 2026120102, 2026120103)
OLD_SEEDS = (20261106, 20261107, 20261108, 2026112301, 2026112302, 2026112303,
             2026112601, 2026112602, 2026112603, 2026112604, 2026112605, 2026112606,
             2026112701, 2026112702, 2026112703)
SOURCES = (0, 1, 3, 4, 7)
PROBES = (0, 1)
POLICY_PARAMETERS = 1499144


def require(condition, message):
    if not condition:
        raise ValueError(message)


def budget(parameters=POLICY_PARAMETERS):
    require(type(parameters) is int and parameters > 0, 'positive integer parameter profile')
    return dict(
        source_outer_optimizer_updates=3600,
        source_outer_updates_by_arm={B1: 1200, B5: 1200, C: 1200},
        source_data_gradient_calls=48000,
        source_data_gradient_calls_by_arm={B1: 9600, B5: 28800, C: 9600},
        disposable_source_sgd_updates=28800,
        identity_pullback_vectors=14400, generator_vjp_calls=0,
        source_gradient_coordinates=48000 * parameters,
        source_task_gradient_coordinates=14400 * parameters,
        source_inner_coordinate_writes=28800 * parameters,
        source_optimizer_coordinate_writes=3600 * parameters,
        source_last200_checkpoints=18, target_last500_checkpoints=24,
        target_adaptation_updates=12000,
        target_adaptation_coordinate_writes=12000 * parameters,
        training_forwards=60000, spatial_readout_calls=120000,
        telemetry_task_records=14400, telemetry_update_records=3600,
        telemetry_inner_support_records=33600,
        telemetry_extra_gradient_norm_reductions=24000,
        target_query_forwards=0, probe_query_reads=0,
        train_initial_bank_reads=0, train_native_steps=0,
        evaluation_episodes=480, evaluation_native_steps_max=146400,
        evaluation_policy_forwards_max=144000, evaluation_stabilization_steps=2400)


def make_science():
    # Only the immutable parent DEFINITION is read/hashed. Input pins are copied
    # as declarations; their referenced files are not opened or rehashed.
    raw = PARENT.read_bytes()
    old = json.loads(raw)
    copied = ('static_template', 'policy', 'architecture', 'context', 'adaptation',
              'fields', 'support_demonstrations', 'query_demonstrations', 'inputs',
              'data_root', 'versions', 'libero_revision',
              'public_weight_pin_declared_not_rehashed', 'closed_loop', 'persistence')
    cfg = {key: deepcopy(old[key]) for key in copied}
    runtime = deepcopy(old['runtime'])
    runtime.update(training_and_cache_wall_seconds_max=None,
                   closed_loop_wall_seconds_max=None,
                   timing_status='pending_synthetic_timing_and_execution_binding')
    cfg.update(
        kind='libero_v3_context_free_inner_horizon_source_ablation', version=1,
        status='protocol_defined_execution_not_bound', formal_result=False,
        scientific_frozen=False, execution_authorized=False,
        parent_definition=dict(path=str(PARENT), sha256=hashlib.sha256(raw).hexdigest()),
        parent_verification_scope='definition bytes only; input pins declared, never rehashed',
        arms=list(ARMS), seeds=list(SEEDS), source_tasks=list(SOURCES), probes=list(PROBES),
        folds=[dict(probe_task=t, source_update_tasks=[x for x in SOURCES if x != t])
               for t in PROBES],
        arm_semantics={A: 'fixed_initialization', B1: 'terminal_query_after_1_SGD',
                       B5: 'terminal_query_after_5_SGD', C: 'unadapted_pooled_support_query'},
        policy_factory='src.algorithms.libero_bc_fomaml_inner_horizon_v1.make_horizon_cohort',
        source_learner='src.algorithms.libero_bc_fomaml_inner_horizon_v1.InnerHorizonLearner',
        target_adapter='src.algorithms.libero_bc_fomaml_v3.adapt500',
        source_optimizer=dict(
            outer_updates=200, inner_steps_by_arm=dict(INNER_STEPS),
            inner_lr=.001, outer_lr=.0003, gradient_clip_norm=1.,
            betas=[.9, .999], eps=1e-8, weight_decay=0.,
            trainable_only=True, create_graph=False, allow_unused=False,
            support_minibatch_rule='same8 causal windows reused at every K iterate',
            query_position='one query forward only after the final SGD step',
            aggregation='four tasks equally weighted; C support/query equally weighted',
            identity_pullback=True, generator_vjp=False, checkpoint='last200_only'),
        sampling=dict(
            source_rng='seed+probe*100000+1000003_CPU_generator',
            target_rng='seed+probe*10000+777_CPU_generator',
            source_batches_shared=['B1', 'B5', 'C'], target_batches_shared=list(ARMS),
            with_replacement=True, batch_size=8, source_steps=200, target_steps=500,
            source_order='ascending_task_id_support_then_query', num_workers=0),
        runtime=runtime, budgets=budget(),
        source_endpoints='last200_only', target_endpoints='last500_only',
        source_query_role='other four source tasks only, within each fold',
        probe_query_role='sealed throughout this fold training and evaluation',
        source_barrier='all9 source endpoints in this fold before probe support',
        continuation=dict(
            candidate=B5, comparisons=[A, C], minimum_gain_successes_per_120=6,
            per_seed_net_nonnegative=True, strict_winning_seeds_at_least=2,
            per_probe_net_successes_minimum=-3, denominator_per_probe=60,
            development_gate_only=True, active_SPT_acceptance=False,
            validation_auto_unlock=False, heldout_auto_unlock=False,
            horizon_comparison='B5-B1 complete paired descriptive totals, per seed/probe and flips',
            horizon_comparison_controls_gate=False),
        source_probe_gate_pass_required_before_new_validation_protocol=True,
        validation_pass_required_before_new_heldout_protocol=True,
        validation_history='tasks2/6 already used in historicalG; development data',
        prohibited_tasks=[2, 5, 6, 8, 9], qualification_reserved_final_allowed=False,
        checkpoint_selection=False, automatic_seed_extension=False,
        interpretation='fixed target budget; K5 reuses support data but uses more source compute',
        output=str(ROOT / 'results/libero-v3-inner-horizon-20261201-v1'),
        checkpoints=str(ROOT / 'checkpoints/libero-v3-inner-horizon-20261201-v1'),
        current_payload_reads=0, current_training_updates=0, current_native_steps=0)
    cfg['closed_loop']['reset_pairing'] = 'all_four_arms_exact_RGB_and_public_state'
    cfg['persistence']['checkpoints'] = '18 source last200 and24 target last500 only'
    return cfg


def assert_fixed_method(cfg):
    require(type(cfg) is dict and json.dumps(cfg, sort_keys=True, allow_nan=False)
            == json.dumps(make_science(), sort_keys=True, allow_nan=False),
            'fixed inner-horizon definition changed')
    require(all(type(s) is int for s in cfg['seeds'])
            and not set(SEEDS) & set(OLD_SEEDS), 'fresh typed seeds required')


def require_execution_binding(*_args, **_kwargs):
    raise PermissionError('inner-horizon protocol only: execution binding required')


def schedule(seed, probe, sizes, *, source):
    require(type(seed) is int and seed in SEEDS and type(probe) is int
            and probe in PROBES and type(source) is bool and type(sizes) is dict,
            'typed fixed schedule identity')
    wanted = ({f'{t}:{r}' for t in SOURCES if t != probe
               for r in ('meta_support', 'meta_query')} if source else {'support'})
    require(set(sizes) == wanted and all(type(n) is int and 1 <= n <= 1024
                                        for n in sizes.values()), 'admitted bounded window sizes only')
    generator = torch.Generator().manual_seed(
        seed + probe * (100000 if source else 10000) + (1000003 if source else 777))
    keys = (sorted(sizes, key=lambda k: (int(k.split(':')[0]),
             ['meta_support', 'meta_query'].index(k.split(':')[1])))
            if source else ['support'])
    return [{key: torch.randint(sizes[key], (8,), generator=generator).tolist()
             for key in keys} for _ in range(200 if source else 500)]


class SourcePartitionGate:
    """Planning receipts only; even admitted plans cannot call a payload loader."""
    def __init__(self, probe):
        require(type(probe) is int and probe in PROBES, 'probe0/1 only')
        self.probe, self.source_completed, self.target_completed = probe, set(), set()
        self.target_started = False

    def plan_admits(self, task, role, purpose, index=None):
        if type(task) is not int or task not in SOURCES:
            raise PermissionError('validation/held-out or malformed task sealed')
        if index is not None and type(index) is not int:
            raise PermissionError('integer row index required')
        if purpose == 'source_update' and task != self.probe and not self.target_started:
            if ((role == 'meta_support' and (index is None or 0 <= index < 30))
                    or (role == 'meta_query' and (index is None or 30 <= index < 50))):
                return True
        if (purpose == 'probe_adaptation' and task == self.probe and role == 'meta_support'
                and len(self.source_completed) == 9 and (index is None or 0 <= index < 30)):
            return True
        if (purpose == 'closed_loop' and task == self.probe
                and role == 'source_initial_0_19' and len(self.target_completed) == 12
                and index is not None and 0 <= index < 20):
            return True
        raise PermissionError('fold barrier, query, role, or row sealed')

    def source_complete(self, seed, arm, updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS[1:]
                and type(updates) is int and updates == 200 and not self.target_started
                and (seed, arm) not in self.source_completed, 'source200 receipt differs')
        self.source_completed.add((seed, arm))

    def target_complete(self, seed, arm, updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS
                and type(updates) is int and updates == 500 and len(self.source_completed) == 9
                and (seed, arm) not in self.target_completed, 'target500 receipt differs')
        self.target_started = True
        self.target_completed.add((seed, arm))

    def read(self, loader, *, task, role, purpose, index=None):
        self.plan_admits(task, role, purpose, index)
        require_execution_binding()
        return loader()


def episodes():
    return [dict(probe_task=t, seed=s, arm=a, initial_state_index=i,
                 episode_id=f'{t}-{s}-{a}-{i:02d}')
            for t in PROBES for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    planned = episodes()
    require(type(rows) is list and len(rows) == len(planned)
            and all(type(row) is dict and set(row) == set(job) | {'success'}
                    and all(type(row[k]) is type(v) and row[k] == v for k, v in job.items())
                    and type(row['success']) is bool for row, job in zip(rows, planned)),
            'complete ordered480 exact typed boolean outcomes required')
    def count(arm, **filters):
        return sum(row['success'] for row in rows if row['arm'] == arm
                   and all(row[k] == v for k, v in filters.items()))
    def compare(control):
        per_seed = {str(s): count(B5, seed=s) - count(control, seed=s) for s in SEEDS}
        per_probe = {str(t): count(B5, probe_task=t) - count(control, probe_task=t) for t in PROBES}
        cells = {(row['probe_task'], row['seed'], row['initial_state_index'], row['arm']):
                 row['success'] for row in rows}
        pairs = [(cells[t, s, i, B5], cells[t, s, i, control])
                 for t in PROBES for s in SEEDS for i in range(20)]
        delta = count(B5) - count(control)
        return dict(control=control, candidate_successes=count(B5), control_successes=count(control),
                    net=delta, per_seed=per_seed, per_probe=per_probe,
                    wins=sum(a and not b for a, b in pairs),
                    losses=sum(b and not a for a, b in pairs),
                    both_success=sum(a and b for a, b in pairs),
                    both_fail=sum(not a and not b for a, b in pairs),
                    passed=(delta >= 6 and min(per_seed.values()) >= 0
                            and sum(v > 0 for v in per_seed.values()) >= 2
                            and min(per_probe.values()) >= -3))
    comparisons = {arm: compare(arm) for arm in (A, C)}
    horizon = compare(B1)
    horizon.pop('passed')  # Descriptive mechanism comparison never selects the gate.
    return dict(
        passed=all(item['passed'] for item in comparisons.values()),
        successes={arm: count(arm) for arm in ARMS}, comparisons=comparisons,
        horizon_descriptive=horizon, denominator_per_arm=120,
        validation_authorized=False, heldout_authorized=False, qualification_authorized=False,
        active_SPT_updated=False, Knowledge_updated=False, historical_results_pooled=False)
