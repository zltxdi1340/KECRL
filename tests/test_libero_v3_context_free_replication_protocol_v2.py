"""Blank new-seed models and invented plans/outcomes; no research payload/SHA."""
from __future__ import annotations

import builtins
import io
import json
import os
from pathlib import Path

import pytest
import torch

from experiments import libero_v3_context_free_replication_protocol_v2 as p
from experiments.libero_v3_source_abc_execution import tensor_hash
from experiments.run_libero_v3_source_abc import schedule
from src.skills import libero_pick_place_spt_context_free_v3 as spt


@pytest.fixture(autouse=True)
def deny_research_payloads(monkeypatch):
    def protect(opener):
        def call(path, *args, **kwargs):
            if isinstance(path, (str, bytes, os.PathLike)):
                value = Path(os.fsdecode(path)).resolve()
                if value.suffix.lower() in ('.pt', '.pth', '.h5', '.hdf5', '.npz', '.npy', '.pruned_init', '.safetensors') \
                        or any(value.is_relative_to(p.ROOT / name) for name in ('results', 'checkpoints', 'datasets')):
                    raise PermissionError('research content/SHA forbidden in replication science tests')
            return opener(path, *args, **kwargs)
        return call
    monkeypatch.setattr(builtins, 'open', protect(builtins.open))
    monkeypatch.setattr(io, 'open', protect(io.open))
    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url',
        lambda *_a, **_k: pytest.fail('no download or pretrained weight load'))


def outcomes(counts=None):
    return [dict(job, success=False if counts is None else
        job['initial_state_index'] < counts(job['probe_task'], job['seed'], job['arm'])) for job in p.episodes()]


def test_only_new_seeds_and_artifact_namespace_change_fixed_method():
    original = json.loads(p.parent.CONFIG.read_text())
    cfg = p.make_science()
    p.assert_fixed_method(cfg)
    changed = {key for key in original if original[key] != cfg[key]}
    assert changed == p.REPLACED_FIELDS
    assert cfg['seeds'] == [2026112604, 2026112605, 2026112606]
    assert not set(cfg['seeds']) & set(original['seeds'])
    for field in ('architecture', 'policy', 'context', 'source_optimizer', 'adaptation',
                  'sampling', 'budgets', 'closed_loop', 'runtime', 'continuation'):
        assert cfg[field] == original[field]
    assert cfg['execution_authorized'] is False and cfg['current_training_updates'] == 0
    assert cfg['replication']['campaigns'] == 1
    assert not cfg['replication']['additional_seeds_allowed']
    assert not cfg['replication']['historical_results_in_primary_decision']
    assert not Path(cfg['output']).exists() and not Path(cfg['checkpoints']).exists()


@pytest.mark.parametrize('field', ['architecture', 'adaptation', 'source_optimizer', 'sampling',
    'budgets', 'closed_loop', 'runtime', 'continuation', 'context'])
def test_fixed_method_rejects_any_method_field_drift(field):
    cfg = p.make_science()
    cfg[field] = {**cfg[field], 'unplanned_tuning': True}
    with pytest.raises(ValueError, match='fixed method changed'):
        p.assert_fixed_method(cfg)


@pytest.mark.parametrize('bad', [list(p.LEGACY_SEEDS), [2026112604.0, 2026112605, 2026112606],
    [2026112604, 2026112605, 2026112607]])
def test_new_seed_list_is_exact_typed_and_not_resampled(bad):
    cfg = p.make_science(); cfg['seeds'] = bad
    with pytest.raises(ValueError):
        p.assert_fixed_method(cfg)


@pytest.mark.parametrize('seed', p.SEEDS)
def test_blank_new_seed_actual1499144_three_arm_byte_pairing_and_frozen_route(seed):
    family = json.loads((p.ROOT / 'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    learning = json.loads((p.ROOT / 'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record = spt.build_context_free_spt(family, learning)
    models = spt.make_context_free_abc(record, p.make_science()['policy'], seed=seed, public_state=None)
    schemas, hashes, storage = [], [], []
    for arm in p.ARMS:
        gen = models[arm]; route = gen.generator_route()
        assert sum(q.numel() for _, q in route) == 1499144
        assert not hasattr(gen, 'context_to_action_head')
        assert all(not q.requires_grad and q.grad is None for q in gen.template.visual_encoder.backbone.parameters())
        schemas.append([(n, str(q.dtype), tuple(q.shape)) for n, q in route])
        hashes.append(tensor_hash(gen.state_dict()))
        storage.append({q.untyped_storage().data_ptr() for q in gen.parameters()})
    assert schemas[0] == schemas[1] == schemas[2] and len(set(hashes)) == 1
    assert all(not storage[i] & storage[j] for i, j in ((0, 1), (0, 2), (1, 2)))
    if os.environ.get('KECRL_REPLICATION_V2_PROOFS') == '1':
        p.write_new(p.LOG / f'isomorphism-{seed}.json', dict(seed=seed, trainable_parameters=1499144,
            context_parameters=0, schemas_identical=True, initial_state_hashes=hashes,
            independent_parameter_storage=True, frozen_parameters_excluded=True, research_payload_reads=0))


@pytest.mark.parametrize('seed', p.SEEDS)
@pytest.mark.parametrize('probe', [0, 1])
def test_real_schedule_uses_actual_new_seed_and_same_legacy_formula(seed, probe):
    sizes = {f'{t}:{r}': 17 + t for t in p.SOURCES if t != probe for r in ('meta_support', 'meta_query')}
    source = schedule(seed, probe, sizes, source=True)
    assert source == schedule(seed, probe, dict(reversed(list(sizes.items()))), source=True)
    assert len(source) == 50 and all(len(row) == 8 for row in source)
    rng = torch.Generator().manual_seed(seed + probe * 100000 + 1000003)
    expected = {key: torch.randint(sizes[key], (8,), generator=rng).tolist() for key in source[0]}
    assert source[0] == expected
    assert source != schedule(p.LEGACY_SEEDS[p.SEEDS.index(seed)], probe, sizes, source=True)
    target = schedule(seed, probe, {'support': 31}, source=False)
    rng = torch.Generator().manual_seed(seed + probe * 10000 + 777)
    assert len(target) == 500 and target[0]['support'] == torch.randint(31, (8,), generator=rng).tolist()
    assert target == schedule(seed, probe, {'support': 31}, source=False)


def test_full_new_seed_planning_barriers_600_9000_360_and_query_loader_never_called():
    source_slots = target_slots = query_calls = 0
    original = (tuple(p.parent.SEEDS), tuple(p.parent.old.SEEDS), tuple(p.parent.ARMS))
    for probe in (0, 1):
        gate = p.SourcePartitionGate(probe)
        with pytest.raises(PermissionError): gate.plan_admits(probe, 'meta_support', 'probe_adaptation', 0)
        for seed in p.SEEDS:
            for arm in p.ARMS[1:]:
                for task in p.SOURCES:
                    if task != probe:
                        assert gate.plan_admits(task, 'meta_support', 'source_update', 0)
                        assert gate.plan_admits(task, 'meta_query', 'source_update', 49)
                gate.source_complete(seed, arm, 50); source_slots += 50
        assert gate.source_completed == {(s, a) for s in p.SEEDS for a in p.ARMS[1:]}
        assert gate.plan_admits(probe, 'meta_support', 'probe_adaptation', 29)
        with pytest.raises(PermissionError): gate.plan_admits(1 - probe, 'meta_query', 'source_update', 30)
        for seed in p.SEEDS:
            for arm in p.ARMS:
                gate.target_complete(seed, arm, 500); target_slots += 500
                with pytest.raises(PermissionError): gate.plan_admits(probe, 'meta_query', 'probe_readout', 30)
        assert gate.target_completed == {(s, a) for s in p.SEEDS for a in p.ARMS}
        assert gate.plan_admits(probe, 'source_initial_0_19', 'closed_loop', 19)
        def query_loader():
            nonlocal query_calls
            query_calls += 1
        with pytest.raises(PermissionError):
            gate.read(query_loader, task=probe, role='meta_query', purpose='probe_readout', index=30)
        with pytest.raises(PermissionError, match='execution binding'):
            gate.read(lambda: pytest.fail('science must not open initial bank'), task=probe,
                role='source_initial_0_19', purpose='closed_loop', index=0)
    assert (source_slots, target_slots, query_calls) == (600, 9000, 0)
    assert original == (tuple(p.parent.SEEDS), tuple(p.parent.old.SEEDS), tuple(p.parent.ARMS))
    assert len({r['episode_id'] for r in p.episodes()}) == 360
    failed = p.decision(outcomes())
    passed = p.decision(outcomes(lambda t, s, a: 7 if a == p.ARMS[1] else 6))
    assert not failed['passed'] and passed['passed']
    if os.environ.get('KECRL_REPLICATION_V2_PROOFS') == '1':
        p.write_new(p.LOG / 'synthetic-plan.json', dict(kind='invented_new_seed_phase_and_boolean_plan',
            new_seeds=list(p.SEEDS), source_update_slots=source_slots, target_update_slots=target_slots,
            optimizer_updates=0, boolean_episodes=360, probe_query_loader_calls=query_calls,
            research_payload_reads=0, all_fail_gate_passed=failed['passed'], exact_boundary_gate_passed=passed['passed']))


@pytest.mark.parametrize('bad', [p.LEGACY_SEEDS[0], 2026112607, 2026112604.0, True])
def test_phase_completion_refuses_old_extra_or_wrongly_typed_seed(bad):
    gate = p.SourcePartitionGate(0)
    with pytest.raises(ValueError): gate.source_complete(bad, p.ARMS[1], 50)
    with pytest.raises(ValueError): gate.target_complete(bad, p.ARMS[1], 500)
    assert not gate.source_completed and not gate.target_completed


@pytest.mark.parametrize('task', [2, 6, 5, 8, 9, True, -1])
@pytest.mark.parametrize('role', ['meta_support', 'meta_query', 'source_initial_0_19', 'qualification', 'reserved', 'final'])
def test_new_replication_cannot_open_sealed_tasks_and_roles(task, role):
    with pytest.raises(PermissionError): p.SourcePartitionGate(0).plan_admits(task, role, 'source_update', 0)


@pytest.mark.parametrize('bad', ['missing', 'duplicate', 'reorder', 'old_seed', 'old_arm', 'nonbool', 'float_seed', 'extra_old_cohort'])
def test_new360_decision_rejects_incomplete_untyped_mixed_history(bad):
    rows = outcomes()
    if bad == 'missing': rows.pop()
    elif bad == 'duplicate': rows[0] = rows[1]
    elif bad == 'reorder': rows[0], rows[1] = rows[1], rows[0]
    elif bad == 'old_seed': rows[0]['seed'] = p.LEGACY_SEEDS[0]
    elif bad == 'old_arm': rows[0]['arm'] = 'B_fomaml'
    elif bad == 'nonbool': rows[0]['success'] = 1
    elif bad == 'float_seed': rows[0]['seed'] = float(rows[0]['seed'])
    else: rows += [dict(job, success=True) for job in p.parent.episodes()]
    with pytest.raises(ValueError): p.decision(rows)


def test_exact_gain_boundary_and_new_seed_output_keys_and_no_unlock():
    rows = outcomes(lambda t, s, a: 7 if a == p.ARMS[1] else 6)
    result = p.decision(rows)
    assert result['passed'] and result['primary_cohort'] == 'final_new360_only'
    for c in result['comparisons'].values():
        assert c['net'] == 6 and c['per_seed'] == {str(s): 2 for s in p.SEEDS}
    assert not any(result[k] for k in ('validation_authorized', 'heldout_authorized', 'active_SPT_accepted',
        'module_registered', 'qualification_authorized', 'Knowledge_updated', 'historical_results_pooled'))
    next(r for r in rows if r['arm'] == p.ARMS[1] and r['success'])['success'] = False
    assert not p.decision(rows)['passed']


def test_high_aggregate_gain_cannot_hide_one_regressing_seed():
    def counts(t, seed, arm):
        if arm == p.ARMS[0]: return 4
        if arm == p.ARMS[2]: return 5
        return 4 if seed == p.SEEDS[1] else 9
    result = p.decision(outcomes(counts))
    c = result['comparisons'][p.ARMS[2]]
    assert c['net'] == 14 and c['per_seed'][str(p.SEEDS[1])] == -2
    assert not c['gates']['each_seed_nonregressing'] and not result['passed']


def test_only_one_strict_winning_seed_fails_original_gate():
    result = p.decision(outcomes(lambda t, s, a: 9 if a == p.ARMS[1] and s == p.SEEDS[0] else 6))
    for c in result['comparisons'].values():
        assert c['net'] == 6 and c['gates']['each_seed_nonregressing']
        assert not c['gates']['at_least2_strict_winning_seeds']
    assert not result['passed']


def test_probe_minus3_pass_minus4_fail_without_changing_total_gain():
    rows = outcomes(lambda t, s, a: (5 if t == 0 else 9) if a == p.ARMS[1] else 6)
    assert p.decision(rows)['passed']
    next(r for r in rows if r['probe_task'] == 0 and r['seed'] == p.SEEDS[0]
        and r['arm'] == p.ARMS[1] and r['initial_state_index'] == 4)['success'] = False
    next(r for r in rows if r['probe_task'] == 1 and r['seed'] == p.SEEDS[0]
        and r['arm'] == p.ARMS[1] and r['initial_state_index'] == 9)['success'] = True
    result = p.decision(rows)
    assert not result['passed']
    for c in result['comparisons'].values():
        assert c['net'] == 6 and c['per_probe']['0'] == -4
        assert not c['gates']['each_probe_not_below_minus3']


def test_parent_declaration_reads_no_models_or_historical_numeric_results(monkeypatch):
    monkeypatch.setattr(p, 'pin', lambda *_a: pytest.fail('declaration must not hash provenance payload'))
    records = p.parent_definitions()
    assert len(records) == 1097 and all(p.parent.old.is_code_or_definition_path(r['path']) for r in records)


@pytest.mark.parametrize('bad', ['missing', 'bad_status', 'changed_component'])
def test_freeze_denies_unproven_science_before_creating_definitions(bad, monkeypatch, tmp_path):
    monkeypatch.setattr(p, 'LOG', tmp_path)
    monkeypatch.setattr(p, 'CONFIG', tmp_path / 'new-science.json')
    monkeypatch.setattr(p, 'FREEZE', tmp_path / 'new-freeze.json')
    validation = []
    if bad != 'missing':
        tested = [p.pin(p.ROOT / n) for n in (p.CODE, p.TEST, p.DOC)]
        if bad == 'changed_component': tested[0] = {**tested[0], 'sha256': '0' * 64}
        proof = dict(status='bad' if bad == 'bad_status' else 'passed_fixed_configuration_new_seed_source_replication_science',
            research_payload_reads=0, research_payload_SHA=0, real_optimizer_updates=0, real_native_steps=0,
            environment_passed=True, tests_passed=1, tested_code=tested)
        path = tmp_path / 'verification.json'; path.write_text(json.dumps(proof)); validation = [p.pin(path)]
    with pytest.raises(ValueError): p.freeze(validation)
    assert not p.CONFIG.exists() and not p.FREEZE.exists()


def test_scientific_binding_never_authorizes_real_execution():
    with pytest.raises(PermissionError): p.require_execution_binding()
    with pytest.raises(PermissionError): p.require_execution_binding('old-train-binding')
