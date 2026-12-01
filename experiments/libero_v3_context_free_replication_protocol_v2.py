"""Prospective new-seed source replication; definitions and synthetic planning only.

No historical globals are patched. Legacy seed slots below are used solely to
reuse tested phase/decision rules, never to initialize a model or sample data.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from experiments import libero_v3_context_free_abc_protocol as parent

ROOT, require, pin, write_new = parent.ROOT, parent.require, parent.pin, parent.write_new
ARMS, SOURCES = tuple(parent.ARMS), tuple(parent.SOURCES)
SEEDS = (2026112604, 2026112605, 2026112606)
LEGACY_SEEDS = tuple(parent.SEEDS)
CONFIG = ROOT / 'configs/libero-v3-context-free-replication-science_v2.json'
FREEZE = ROOT / 'configs/libero-v3-context-free-replication-scientific-freeze_v2.json'
PARENT_BINDING = ROOT / 'configs/libero-v3-context-free-replication-eval-binding_v1.json'
PRIOR_RESULT = ROOT / 'docs/libero-v3-context-free-abc-evaluation-results-2026-11-24.md'
RATIONALE = ROOT / 'docs/libero-v3-context-free-replication-evaluation-results-2026-11-26.md'
LOG = ROOT / 'logs/libero-v3-context-free-replication-freeze-20261126-v2'
CODE = 'experiments/libero_v3_context_free_replication_protocol_v2.py'
TEST = 'tests/test_libero_v3_context_free_replication_protocol_v2.py'
DOC = 'docs/libero-v3-context-free-final-seed-plan-2026-11-26.md'
REPLACED_FIELDS = frozenset(('kind', 'version', 'seeds', 'output', 'checkpoints', 'comparison_interpretation'))


def parent_definitions():
    """Read a code-closure declaration; do not run the payload preflight."""
    declared = json.loads(PARENT_BINDING.read_text())
    require(declared['status'] == 'bound_context_free_replication_eval_before_payload', 'wrong parent evaluation lineage')
    dependencies = declared['code_dependencies']
    require(all(parent.old.is_code_or_definition_path(x['path']) for x in dependencies),
        'scientific closure excludes research payloads')
    return dependencies


def assert_fixed_method(cfg):
    original = json.loads(parent.CONFIG.read_text())
    require(set(cfg) == set(original) | {'replication'}, 'unexpected replication fields')
    for key, value in original.items():
        if key not in REPLACED_FIELDS:
            require(type(cfg[key]) is type(value) and cfg[key] == value, 'fixed method changed: ' + key)
    require(cfg['seeds'] == list(SEEDS) and all(type(s) is int for s in cfg['seeds'])
        and not set(SEEDS) & set(original['seeds']), 'new seeds must be fixed and disjoint')


def make_science():
    cfg = deepcopy(json.loads(parent.CONFIG.read_text()))
    cfg.update(kind='libero_v3_context_free_final_exploratory_seed_group', version=2, seeds=list(SEEDS),
        output=str(ROOT / 'results/libero-v3-context-free-replication-20261126-v2'),
        checkpoints=str(ROOT / 'checkpoints/libero-v3-context-free-replication-20261126-v2'),
        comparison_interpretation='exploratory additional group requested after two failed gates; fixed method and known source tasks/initials',
        replication=dict(parent_science=pin(parent.CONFIG), parent_scientific_freeze=pin(parent.FREEZE),
            parent_evaluation_definition=pin(PARENT_BINDING), prior_result_report=pin(PRIOR_RESULT),
            rationale=pin(RATIONALE), seed_selection='date20261126 next consecutive ordinals04/05/06; no model or seed screening',
            seed_candidates_screened=0, campaigns=1, additional_seeds_allowed=False,
            current_user_authorization='再补最后一组种子，新seed',
            previous_no_additional_seed_rule_overridden_by_current_user=True,
            adaptive_extension_after_known_failure=True, evidence_role='exploratory_not_confirmatory',
            final_additional_group=True, previous_two_failed_groups_preserved=True,
            historical_results_in_primary_decision=False, historical_reporting='side_by_side_only_no_pooling',
            primary_decision='complete_new360_only_with_original_gate',
            prior_failed_gate_preserved=True, new_success_does_not_erase_old_seed_regression=True,
            failed_replication='stop_this_fixed_candidate_campaign; no automatic retuning_or_retry',
            successful_replication='source_development_replication_only; historical_instability_retained; no_later_partition_unlock',
            technical_stop='incomplete_not_scientific_failure; preserve_outputs; recovery_requires_new_versioned_binding',
            checkpoint_reuse=False, historical_A_or_C_result_substitution=False,
            new_training_and_evaluation_bindings_required=True,
            current_phase='scientific_freeze_and_zero_research_synthetic_validation_only',
            model_rng='actual_new_seed; never legacy_bookkeeping_slot',
            phase_and_decision_compatibility='legacy_seed_slot_mapping_is_metadata_only; return_actual_new_seed_keys'))
    assert_fixed_method(cfg)
    return cfg


def _legacy_slot(seed):
    require(type(seed) is int and seed in SEEDS, 'fixed new seed identity required')
    return LEGACY_SEEDS[SEEDS.index(seed)]


class SourcePartitionGate:
    """Reuse immutable fold rules. This planning gate cannot open a payload."""
    def __init__(self, probe):
        self._gate = parent.SourcePartitionGate(probe)
        self.probe = probe

    @property
    def source_completed(self):
        return {(SEEDS[LEGACY_SEEDS.index(seed)], arm) for seed, arm in self._gate.source_completed}

    @property
    def target_completed(self):
        return {(SEEDS[LEGACY_SEEDS.index(seed)], arm) for seed, arm in self._gate.target_completed}

    @property
    def target_started(self):
        return self._gate.target_started

    def source_complete(self, seed, arm, updates):
        self._gate.source_complete(_legacy_slot(seed), arm, updates)

    def target_complete(self, seed, arm, updates):
        self._gate.target_complete(_legacy_slot(seed), arm, updates)

    def plan_admits(self, task, role, purpose, index=None):
        return self._gate.plan_admits(task, role, purpose, index)

    def read(self, loader, *, task, role, purpose, index=None):
        self.plan_admits(task, role, purpose, index)
        require_execution_binding()


def require_execution_binding(*_args, **_kwargs):
    raise PermissionError('replication science freeze is not a source training/evaluation execution binding')


def episodes():
    return [dict(probe_task=t, seed=s, arm=a, initial_state_index=i,
        episode_id=f'{t}-{s}-{a}-{i:02d}')
        for t in (0, 1) for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    planned = episodes()
    require(len(rows) == len(planned) and all(all(type(row.get(k)) is type(v) and row.get(k) == v
        for k, v in job.items()) and type(row.get('success')) is bool
        for row, job in zip(rows, planned)), 'complete ordered new360 boolean coverage required')
    # Only the already-recorded boolean outcomes go through these old seed slots.
    mapped = [dict(row, seed=_legacy_slot(row['seed']),
        episode_id=f"{row['probe_task']}-{_legacy_slot(row['seed'])}-{row['arm']}-{row['initial_state_index']:02d}")
        for row in rows]
    result = parent.decision(mapped)
    for comparison in result['comparisons'].values():
        comparison['per_seed'] = {str(seed): comparison['per_seed'][str(slot)]
            for seed, slot in zip(SEEDS, LEGACY_SEEDS)}
    result.update(stage='context_free_final_exploratory_seed_group',
        primary_cohort='final_new360_only', historical_results_pooled=False, original_failed_result_preserved=True,
        qualification_authorized=False, Knowledge_updated=False,
        exploratory_after_known_failure=True, previous_two_failed_groups_preserved=True)
    return result


def freeze(validation):
    require(not CONFIG.exists() and not FREEZE.exists(), 'new scientific definitions cannot be overwritten')
    require(bool(validation), 'synthetic validation evidence required')
    for item in validation:
        path = Path(item['path'])
        require(path.parent == LOG and path.suffix in ('.json', '.xml', '.log') and pin(path) == item,
            'this campaign validation metadata only')
    proof_pin = next((x for x in validation if Path(x['path']).name == 'verification.json'), None)
    require(proof_pin is not None, 'machine verification required')
    proof = json.loads(Path(proof_pin['path']).read_text())
    require(proof['status'] == 'passed_fixed_configuration_new_seed_source_replication_science'
        and proof['research_payload_reads'] == proof['research_payload_SHA'] == proof['real_optimizer_updates']
        == proof['real_native_steps'] == 0 and proof['environment_passed'] and proof['tests_passed'] > 0,
        'zero-research science verification required')
    require({x['path'] for x in proof['tested_code']} == {str(ROOT / n) for n in (CODE, TEST, DOC)}
        and all(pin(x['path']) == x for x in proof['tested_code']), 'all current science components tested')
    require(len(proof['isomorphism']) == 3, 'three actual blank-new-seed proofs required')
    for seed, item in zip(SEEDS, proof['isomorphism']):
        require(Path(item['path']).parent == LOG and pin(item['path']) == item, 'new-seed proof changed')
        row = json.loads(Path(item['path']).read_text())
        require(row['seed'] == seed and row['trainable_parameters'] == 1499144 and row['context_parameters'] == 0
            and row['schemas_identical'] and len(set(row['initial_state_hashes'])) == 1
            and row['independent_parameter_storage'] and row['frozen_parameters_excluded']
            and row['research_payload_reads'] == 0, 'blank new-seed byte pairing required')
    plan_pin = proof['synthetic_plan']
    require(Path(plan_pin['path']).parent == LOG and pin(plan_pin['path']) == plan_pin, 'synthetic plan changed')
    plan = json.loads(Path(plan_pin['path']).read_text())
    require(plan['new_seeds'] == list(SEEDS) and plan['source_update_slots'] == 600
        and plan['target_update_slots'] == 9000 and plan['boolean_episodes'] == 360
        and plan['probe_query_loader_calls'] == plan['research_payload_reads'] == plan['optimizer_updates'] == 0
        and not plan['all_fail_gate_passed'] and plan['exact_boundary_gate_passed'], 'complete synthetic planning proof')
    parent.validate_freeze()  # Definition/old synthetic proof integrity, not research execution preflight.
    deps = {x['path']: x for x in parent_definitions()}
    for item in deps.values():
        require(pin(item['path']) == item, 'immutable parent method changed: ' + item['path'])
    cfg = make_science()
    paths = [ROOT / n for n in (CODE, TEST, DOC)] + [parent.CONFIG, parent.FREEZE,
        PARENT_BINDING, PRIOR_RESULT, RATIONALE]
    for path in paths:
        item = pin(path)
        require(item['path'] not in deps or deps[item['path']] == item, 'parent closure conflict')
        deps[item['path']] = item
    write_new(CONFIG, cfg)
    deps[str(CONFIG)] = pin(CONFIG)
    write_new(FREEZE, dict(status='scientific_frozen_execution_not_bound', science=pin(CONFIG),
        dependencies=[deps[k] for k in sorted(deps)], validation=validation,
        research_payload_reads=0, research_payload_SHA=0, real_training_updates=0, real_native_steps=0))
    return validate_freeze()


def validate_freeze():
    cfg = json.loads(CONFIG.read_text())
    value = json.loads(FREEZE.read_text())
    require(cfg == make_science() and value['science'] == pin(CONFIG)
        and value['status'] == 'scientific_frozen_execution_not_bound', 'replication frozen scope changed')
    require(value['research_payload_reads'] == value['research_payload_SHA']
        == value['real_training_updates'] == value['real_native_steps'] == 0, 'science phase executed research')
    require(all(parent.old.is_code_or_definition_path(x['path']) for x in value['dependencies']),
        'research payload in scientific closure')
    for item in value['dependencies'] + value['validation']:
        require(pin(item['path']) == item, 'scientific dependency changed: ' + item['path'])
    closure = {x['path']: x['sha256'] for x in value['dependencies']}
    require({x['path']: x['sha256'] for x in parent_definitions()}.items() <= closure.items(),
        'complete parent method closure required')
    for path in [ROOT / n for n in (CODE, TEST, DOC)] + [CONFIG, parent.CONFIG, parent.FREEZE,
            PARENT_BINDING, PRIOR_RESULT, RATIONALE]:
        require(closure.get(str(path)) == pin(path)['sha256'], 'unbound scientific component')
    return cfg, value
