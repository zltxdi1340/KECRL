"""Invented boolean outcomes and metadata only, no demonstrations or simulator."""
from copy import deepcopy

import pytest

from experiments import libero_v3_source_abc_protocol as p


def outcomes():
    return [{**job, 'success': job['initial_state_index'] < (7 if job['arm'] == 'B_fomaml' else 6)} for job in p.episodes()]


def test_exact_budget_math_and_three_arm_360_schedule():
    b = p.budget()
    assert b['policy_trainable_parameters'] == 1499144
    assert b['context_parameters'] == 19789 and b['generator_trainable_parameters'] == 1518933
    assert (b['source_outer_optimizer_updates'], b['disposable_source_sgd_updates'], b['source_data_gradient_calls'], b['generator_vjp_calls']) == (600, 1200, 4800, 2400)
    assert b['target_policies'] == 18 and b['target_adaptation_updates'] == 9000
    assert b['closed_loop_episodes'] == len(p.episodes()) == 360
    assert b['native_steps_max'] == 109800 and b['stabilization_steps'] == 1800
    assert b['feature_cache_payload_bytes_per_fold_max'] <= 7 * 1024**3
    assert b['source_gradient_coordinates'] == 4800 * 1499144
    assert b['generator_gradient_coordinates'] == 2400 * 1518933
    assert len({j['episode_id'] for j in p.episodes()}) == 360


@pytest.mark.parametrize('probe', [0, 1])
def test_fold_source_feedback_probe_query_barrier_and_scientific_read_denial(probe):
    gate = p.SourcePartitionGate(probe)
    other = 1 - probe
    assert gate.plan_admits(other, 'meta_query', 'source_update', index=30)
    assert gate.plan_admits(probe, 'meta_support', 'probe_adaptation', index=0)
    with pytest.raises(PermissionError):gate.plan_admits(probe, 'meta_query', 'source_update')
    with pytest.raises(PermissionError):gate.plan_admits(probe, 'meta_query', 'probe_readout')
    for seed in p.SEEDS:
        for arm in p.ARMS:gate.mark_completed(seed, arm, 500)
    assert gate.plan_admits(probe, 'meta_query', 'probe_readout', index=49)
    assert gate.plan_admits(probe, 'source_initial_0_19', 'closed_loop', index=19)
    for task, role, purpose, index in [(probe, 'meta_support', 'probe_adaptation', 30),
        (other, 'meta_query', 'source_update', 29), (probe, 'source_initial_0_19', 'closed_loop', 20)]:
        with pytest.raises(PermissionError):gate.plan_admits(task, role, purpose, index=index)
    called = []
    with pytest.raises(PermissionError, match='execution binding'):
        gate.read(lambda: called.append(1), task=probe, role='meta_query', purpose='probe_readout')
    assert not called


@pytest.mark.parametrize('task', [2, 6, 5, 8, 9])
@pytest.mark.parametrize('role', ['meta_support', 'meta_query', 'source_initial_0_19', 'qualification', 'reserved', 'final'])
def test_non_source_stays_sealed_even_after_all_source_adaptations(task, role):
    gate = p.SourcePartitionGate(0)
    for seed in p.SEEDS:
        for arm in p.ARMS:gate.mark_completed(seed, arm, 500)
    with pytest.raises(PermissionError):gate.plan_admits(task, role, 'source_update')


@pytest.mark.parametrize('bad', ['threshold_nextbelow', 'seed_regression', 'one_seed_only', 'probe_regression', 'missing', 'duplicate', 'nonboolean'])
def test_raw_development_continuation_gates_and_full_coverage(bad):
    rows = outcomes()
    if bad == 'threshold_nextbelow':
        next(r for r in rows if r['arm'] == 'B_fomaml' and r['success'])['success'] = False
    elif bad == 'seed_regression':
        for r in rows:
            if r['seed'] == p.SEEDS[0] and r['arm'] == 'B_fomaml':r['success'] = r['initial_state_index'] < 5
            elif r['arm'] == 'B_fomaml':r['success'] = r['initial_state_index'] < 10
    elif bad == 'one_seed_only':
        for r in rows:
            if r['arm'] == 'B_fomaml':r['success'] = r['initial_state_index'] < (10 if r['seed'] == p.SEEDS[0] else 6)
    elif bad == 'probe_regression':
        for r in rows:
            if r['arm'] == 'B_fomaml':r['success'] = r['initial_state_index'] < (4 if r['probe_task'] == 0 else 15)
    elif bad == 'missing':rows.pop()
    elif bad == 'duplicate':rows[0] = deepcopy(rows[1])
    else:rows[0]['success'] = 1
    if bad in ['missing', 'duplicate', 'nonboolean']:
        with pytest.raises(ValueError):p.decision(rows)
    else:assert p.decision(rows)['passed'] is False


def test_exact_six_success_gain_pass_is_not_authority_for_later_stages():
    value = p.decision(outcomes())
    assert value['passed'] and all(v['net'] == 6 for v in value['comparisons'].values())
    assert not value['validation_authorized'] and not value['heldout_authorized']
    assert not value['active_SPT_accepted'] and not value['module_registered']


def test_exact_probe_retreat_boundary_minus3_is_admissible():
    rows = outcomes()
    for row in rows:
        if row['arm'] == 'B_fomaml':row['success'] = row['initial_state_index'] < (5 if row['probe_task'] == 0 else 9)
    value = p.decision(rows)
    assert value['passed'] and all(v['per_probe']['0'] == -3 for v in value['comparisons'].values())


def test_science_definition_has_no_execution_authority_or_payload_inpins():
    cfg = p.make_science()
    assert cfg['execution_authorized'] is False and cfg['current_payload_reads'] == cfg['current_training_updates'] == cfg['current_native_steps'] == 0
    assert cfg['source_tasks'] == [0, 1, 3, 4, 7] and cfg['seeds'] == [2026112301, 2026112302, 2026112303]
    with pytest.raises(PermissionError):p.require_execution_binding()


def test_science_helpers_do_not_alias_constants_and_identity_types_are_strict():
    cfg = p.make_science();cfg['source_tasks'].clear();cfg['arms'].clear()
    assert p.SOURCES == [0, 1, 3, 4, 7] and len(p.ARMS) == 3
    gate = p.SourcePartitionGate(0)
    with pytest.raises(ValueError):gate.mark_completed(float(p.SEEDS[0]), p.ARMS[0], 500)
    rows = outcomes();rows[0]['seed'] = float(rows[0]['seed'])
    with pytest.raises(ValueError):p.decision(rows)


def test_scientific_closure_filters_historical_payload_pins_without_opening_them(monkeypatch):
    def forbidden(*_a, **_k):pytest.fail('historical payload hashing is not a scientific preflight')
    monkeypatch.setattr(p, 'pin', forbidden)
    selected, historical = p.scientific_code_inputs()
    assert selected and historical and all(p.is_code_or_definition_path(r['path']) for r in selected)
    assert all(not p.is_code_or_definition_path(r['path']) for r in historical)
    assert any('/results/' in r['path'] for r in historical)
    assert not p.is_code_or_definition_path(p.ROOT / 'results/old-result.json')
    assert not p.is_code_or_definition_path(p.ROOT / 'datasets/old-demo.hdf5')
    assert p.is_code_or_definition_path(p.ROOT / 'scripts/with_storage.sh')
