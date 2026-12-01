"""Blank new-seed models and invented plans/outcomes; no research payload/SHA."""
from __future__ import annotations

import builtins
import io
import json
import os
from pathlib import Path
from copy import deepcopy
import math

import pytest
import torch

from experiments import libero_v3_outer200_protocol as p
from experiments.libero_v3_source_abc_execution import tensor_hash
from experiments.libero_v3_outer200_protocol import schedule
from src.skills import libero_pick_place_spt_context_free_v3 as spt
from experiments.run_libero_v3_source_abc import schedule as old_schedule
from experiments.libero_v3_source_abc_execution import frozen_hash
from src.algorithms import libero_bc_fomaml_context_free_outer200 as learner200
from src.algorithms import libero_bc_fomaml_context_free_v3 as learner50
from src.algorithms import libero_bc_fomaml_v3 as fixed_target
from src.algorithms.libero_bc_fomaml import clip_gradient_tuple
from test_libero_v3_context_free_abc import TinyGenerator, TinyPolicy, tiny_validate, batch, task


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


def test_only_declared_outer_budget_namespace_and_telemetry_change():
    original = json.loads(p.parent.CONFIG.read_text())
    cfg = p.make_science()
    paths = p.assert_fixed_method(cfg)
    expected = set(p.changes()) | {'source_endpoints', 'source_optimizer.outer_updates',
        'source_optimizer.updates_per_seed_fold_learned_arm','source_optimizer.total_B_prime',
        'source_optimizer.total_C_prime','persistence.checkpoints'}
    expected |= {'budgets.'+key for key in set(original['budgets'])|set(cfg['budgets'])
        if original['budgets'].get(key)!=cfg['budgets'].get(key)}
    assert paths == expected
    assert cfg['seeds'] == [2026112701,2026112702,2026112703]
    assert not set(cfg['seeds']) & set(p.OLD_SEEDS)
    for field in ('architecture','policy','context','adaptation','sampling','closed_loop','runtime','continuation'):
        assert cfg[field] == original[field]
    assert cfg['source_optimizer']['outer_updates']==200
    assert cfg['source_endpoints']=='last200_only' and cfg['target_endpoints']=='last500_only'
    assert not cfg['execution_authorized'] and cfg['current_training_updates']==0
    assert not cfg['outer_200']['endpoint_selection'] and not cfg['outer_200']['automatic_seed_extension']
    assert not Path(cfg['output']).exists() and not Path(cfg['checkpoints']).exists()


@pytest.mark.parametrize('field', ['architecture', 'adaptation', 'source_optimizer', 'sampling',
    'budgets', 'closed_loop', 'runtime', 'continuation', 'context'])
def test_fixed_method_rejects_any_method_field_drift(field):
    cfg = p.make_science()
    cfg[field] = {**cfg[field], 'unplanned_tuning': True}
    with pytest.raises(ValueError, match='fixed outer200 definition changed'):
        p.assert_fixed_method(cfg)


@pytest.mark.parametrize('bad', [list(p.LEGACY_SEEDS), [2026112701.0, 2026112702, 2026112703],
    [2026112701, 2026112702, 2026112704]])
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
    if os.environ.get('KECRL_OUTER200_PROOFS') == '1':
        p.write_new(p.LOG / f'isomorphism-{seed}.json', dict(seed=seed, trainable_parameters=1499144,
            context_parameters=0, schemas_identical=True, initial_state_hashes=hashes,
            independent_parameter_storage=True, frozen_parameters_excluded=True, research_payload_reads=0))


@pytest.mark.parametrize('seed', p.SEEDS)
@pytest.mark.parametrize('probe', [0, 1])
def test_real_schedule_uses_actual_new_seed_and_same_legacy_formula(seed, probe):
    sizes = {f'{t}:{r}': 17 + t for t in p.SOURCES if t != probe for r in ('meta_support', 'meta_query')}
    source = schedule(seed, probe, sizes, source=True)
    assert source == schedule(seed, probe, dict(reversed(list(sizes.items()))), source=True)
    assert len(source) == 200 and all(len(row) == 8 for row in source)
    rng = torch.Generator().manual_seed(seed + probe * 100000 + 1000003)
    expected = {key: torch.randint(sizes[key], (8,), generator=rng).tolist() for key in source[0]}
    assert source[0] == expected
    assert source[:50] == old_schedule(seed, probe, sizes, source=True)
    assert source[:50] != old_schedule(p.LEGACY_SEEDS[p.SEEDS.index(seed)], probe, sizes, source=True)
    target = schedule(seed, probe, {'support': 31}, source=False)
    rng = torch.Generator().manual_seed(seed + probe * 10000 + 777)
    assert len(target) == 500 and target[0]['support'] == torch.randint(31, (8,), generator=rng).tolist()
    assert target == schedule(seed, probe, {'support': 31}, source=False)
    assert target == old_schedule(seed, probe, {'support':31}, source=False)


def test_full_new_seed_planning_barriers_2400_9000_360_and_query_loader_never_called():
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
                gate.source_complete(seed, arm, 200); source_slots += 200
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
    assert (source_slots, target_slots, query_calls) == (2400, 9000, 0)
    assert original == (tuple(p.parent.SEEDS), tuple(p.parent.old.SEEDS), tuple(p.parent.ARMS))
    assert len({r['episode_id'] for r in p.episodes()}) == 360
    failed = p.decision(outcomes())
    passed = p.decision(outcomes(lambda t, s, a: 7 if a == p.ARMS[1] else 6))
    assert not failed['passed'] and passed['passed']
    if os.environ.get('KECRL_OUTER200_PROOFS') == '1':
        p.write_new(p.LOG / 'synthetic-plan.json', dict(kind='invented_new_seed_phase_and_boolean_plan',
            new_seeds=list(p.SEEDS), source_update_slots=source_slots, target_update_slots=target_slots,
            optimizer_updates=0, boolean_episodes=360, probe_query_loader_calls=query_calls,
            research_payload_reads=0, all_fail_gate_passed=failed['passed'], exact_boundary_gate_passed=passed['passed']))


@pytest.mark.parametrize('bad', [p.LEGACY_SEEDS[0], 2026112704, 2026112701.0, True])
def test_phase_completion_refuses_old_extra_or_wrongly_typed_seed(bad):
    gate = p.SourcePartitionGate(0)
    with pytest.raises(ValueError): gate.source_complete(bad, p.ARMS[1], 200)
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
    assert result['passed'] and result['primary_cohort'] == 'new_outer200_360_only'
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
    assert len(records) == 1121 and all(p.parent.old.is_code_or_definition_path(r['path']) for r in records)


@pytest.mark.parametrize('bad', ['missing', 'bad_status', 'changed_component'])
def test_freeze_denies_unproven_science_before_creating_definitions(bad, monkeypatch, tmp_path):
    monkeypatch.setattr(p, 'LOG', tmp_path)
    monkeypatch.setattr(p, 'CONFIG', tmp_path / 'new-science.json')
    monkeypatch.setattr(p, 'FREEZE', tmp_path / 'new-freeze.json')
    validation = []
    if bad != 'missing':
        tested = [p.pin(p.ROOT / n) for n in p.CODE + [p.TEST, p.DOC]]
        if bad == 'changed_component': tested[0] = {**tested[0], 'sha256': '0' * 64}
        proof = dict(status='bad' if bad == 'bad_status' else 'passed_outer200_science_and_zero_research_synthetic',
            research_payload_reads=0, research_payload_SHA=0, real_optimizer_updates=0, real_native_steps=0,
            environment_passed=True, tests_passed=1, tested_code=tested)
        path = tmp_path / 'verification.json'; path.write_text(json.dumps(proof)); validation = [p.pin(path)]
    with pytest.raises(ValueError): p.freeze(validation)
    assert not p.CONFIG.exists() and not p.FREEZE.exists()


def test_scientific_binding_never_authorizes_real_execution():
    with pytest.raises(PermissionError): p.require_execution_binding()
    with pytest.raises(PermissionError): p.require_execution_binding('old-train-binding')


@pytest.fixture
def tiny(monkeypatch):
    for module in (learner200, learner50, fixed_target):
        monkeypatch.setattr(module, 'validate_policy', tiny_validate)


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('value', [0., .3, 1., 4.])
def test_clip_math_exactly_preserves_original_including_equal_limit(dtype, value):
    values = (torch.tensor([value], dtype=dtype), torch.zeros(2, dtype=dtype))
    old, norm = clip_gradient_tuple(values, 1.)
    new, new_norm, scale = learner200.clip_with_telemetry(values, 1.)
    assert norm == new_norm and all(torch.equal(a,b) for a,b in zip(old,new))
    assert (scale < 1.) is (value >= 1.)
    assert all(not x.requires_grad for x in new)


@pytest.mark.parametrize('value', [float('inf'), float('nan')])
def test_nonfinite_norm_fails_closed(value):
    with pytest.raises(ValueError): learner200.clip_with_telemetry((torch.tensor([value]),), 1.)


@pytest.mark.parametrize('arm',p.ARMS[1:])
def test_analytic_first_order_and_telemetry_no_extra_autograd_or_forward(arm,tiny,monkeypatch):
    generator = TinyGenerator(arm)
    learner = learner200.ContextFreeOuter200Learner(generator,probe_task=0)
    calls = dict(forward=0,grad=0)
    old_forward, old_grad = TinyPolicy.forward_feature_sequence, torch.autograd.grad
    def forward(self,*args):
        calls['forward'] += 1
        return old_forward(self,*args)
    def grad(loss,parameters,**kwargs):
        assert kwargs == dict(create_graph=False,allow_unused=False)
        assert all(x.requires_grad for x in parameters)
        calls['grad'] += 1
        return old_grad(loss,parameters,**kwargs)
    monkeypatch.setattr(TinyPolicy,'forward_feature_sequence',forward)
    monkeypatch.setattr(torch.autograd,'grad',grad)
    output, receipt = learner.task_gradients(task(1,support=1.,query=.3),arm)
    theta=float(generator.template.weight)
    sg=2*(theta-1.)
    if arm==p.ARMS[1]:
        adapted=theta-.001*sg*min(1.,1./(abs(sg)+1e-6))
        qg=2*(adapted-.3);expected=qg
    else:
        qg=2*(theta-.3);expected=(sg+qg)/2
    # The independent scalar formula uses Python floats; the seven-dimensional
    # masked reduction is FP32. Keep a four-epsilon error bound here while the
    # old/new implementation comparisons below remain bitwise exact.
    tolerance=4*torch.finfo(torch.float32).eps
    assert float(output[0])==pytest.approx(expected,abs=tolerance)
    assert calls==dict(forward=2,grad=2)
    assert float(generator.template.weight)==theta and generator.template.weight.grad is None
    row=receipt['telemetry']
    assert row['support_gradient_norm']==pytest.approx(abs(sg),abs=tolerance)
    assert row['query_gradient_norm']==pytest.approx(abs(qg),abs=tolerance)
    assert row['task_gradient_norm']==pytest.approx(abs(expected),abs=tolerance)
    assert row['support_clip_applied'] is (arm==p.ARMS[1])
    assert row['support_clip_triggered'] is (arm==p.ARMS[1])
    assert (row['support_clip_scale'] is None) is (arm==p.ARMS[2])
    assert learner.telemetry_extra_norm_reductions==(1 if arm==p.ARMS[1] else 3)
    assert receipt['generator_vjp_calls']==0


@pytest.mark.parametrize('arm',p.ARMS[1:])
def test_first50_weights_adam_state_and_batches_identical_to_original(arm,tiny):
    old_generator=TinyGenerator(arm);new_generator=deepcopy(old_generator)
    old=learner50.ContextFreeFirstOrderLearnerV3(old_generator,probe_task=0)
    new=learner200.ContextFreeOuter200Learner(new_generator,probe_task=0)
    sizes={f'{t}:{role}':17+t for t in p.SOURCES if t!=0 for role in ('meta_support','meta_query')}
    old_plan=old_schedule(p.SEEDS[0],0,sizes,source=True);new_plan=p.schedule(p.SEEDS[0],0,sizes,source=True)
    assert new_plan[:50]==old_plan
    for step in range(50):
        tasks=[task(t,support=(old_plan[step][f'{t}:meta_support'][0]+1)/30,
            query=(old_plan[step][f'{t}:meta_query'][0]+1)/30) for t in p.SOURCES if t!=0]
        old_receipt=old.step(tasks,arm);new_receipt=new.step(tasks,arm)
        assert {k:new_receipt[k] for k in old_receipt}==old_receipt
        assert tensor_hash(old_generator.state_dict())==tensor_hash(new_generator.state_dict())
        assert old.optimizer.param_groups[0]['lr']==new.optimizer.param_groups[0]['lr']==.0003
        for a,b in zip(old.optimizer.state.values(),new.optimizer.state.values()):
            assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    if os.environ.get('KECRL_OUTER200_PROOFS')=='1':
        p.write_new(p.LOG/f'prefix50-{arm}.json',dict(arm=arm,updates=50,model_and_Adam_bytes_identical=True,
            actual_new_seed=p.SEEDS[0],sampling_prefix_identical=True,research_payload_reads=0))


@pytest.mark.parametrize('arm',p.ARMS[1:])
def test_scalar_task_dispersion_and_clip_frequencies_independent_formulas(arm,tiny):
    gen=TinyGenerator(arm);learner=learner200.ContextFreeOuter200Learner(gen,probe_task=0)
    tasks=[task(t,support=1. if t==1 else .01*t,query=.07*t) for t in (1,3,4,7)]
    telemetry=learner.step(tasks,arm)['telemetry'];rows=telemetry['tasks']
    values=[]
    for t in (1,3,4,7):
        theta=.10000000149011612;support=1. if t==1 else float(torch.tensor(.01*t))
        query=float(torch.tensor(.07*t));sg=2*(theta-support)
        adapted=theta-.001*sg*min(1.,1./(abs(sg)+1e-6)) if arm==p.ARMS[1] else theta
        qg=2*(adapted-query);values.append(qg if arm==p.ARMS[1] else (sg+qg)/2)
    mean=sum(values)/4
    expected=math.sqrt(sum((x-mean)**2 for x in values)/4)
    assert telemetry['task_gradient_rms_dispersion']==pytest.approx(expected,abs=1e-7)
    assert telemetry['preclip_mean_gradient_norm']==pytest.approx(abs(mean),abs=1e-7)
    assert telemetry['outer_clip_triggered']==(telemetry['outer_clip_scale']<1.)
    counts=telemetry['cumulative_clipping'];assert counts['outer_events']==1
    if arm==p.ARMS[1]:
        assert counts['support_events']==4 and counts['support_clipped']==1
        assert telemetry['support_clipping_frequency']==.25
    else:
        assert counts['support_events']==counts['support_clipped']==0
        assert telemetry['support_clipping_frequency'] is None
    assert len(rows)==4 and all(not isinstance(v,torch.Tensor) for row in rows for v in row.values())


@pytest.mark.parametrize('steps', [50,199,201,200.,True])
def test_source_phase_rejects_old_partial_extra_or_untyped_completion(steps):
    gate=p.SourcePartitionGate(0)
    with pytest.raises(ValueError):gate.source_complete(p.SEEDS[0],p.ARMS[1],steps)
    assert not gate.source_completed


@pytest.mark.parametrize('condition',['old_seed','bool_seed','extra_role','probe_query','too_many_windows','bool_window_count'])
def test_schedule_rejects_unplanned_scope(condition):
    sizes={f'{t}:{role}':19 for t in p.SOURCES if t!=0 for role in ('meta_support','meta_query')}
    seed=p.SEEDS[0]
    if condition=='old_seed':seed=p.OLD_SEEDS[0]
    elif condition=='bool_seed':seed=True
    elif condition=='extra_role':sizes['2:meta_support']=19
    elif condition=='probe_query':sizes['0:meta_query']=19
    elif condition=='too_many_windows':sizes['1:meta_support']=1025
    else:sizes['1:meta_support']=True
    with pytest.raises(ValueError):p.schedule(seed,0,sizes,source=True)


def test_derived_budget_every_field_and_telemetry_costs_are_explicit():
    cfg=p.make_science();b=cfg['budgets'];original=json.loads(p.parent.CONFIG.read_text())['budgets'];P=1499144
    assert b['source_outer_optimizer_updates']==2400 and b['source_data_gradient_calls']==19200
    assert b['disposable_source_sgd_updates']==4800 and b['identity_pullback_vectors']==9600
    assert b['source_gradient_coordinates']==19200*P and b['source_task_gradient_coordinates']==9600*P
    assert b['source_inner_coordinate_writes']==4800*P and b['generator_optimizer_coordinate_writes']==2400*P
    assert b['target_adaptation_coordinate_writes']==9000*P and b['training_forwards']==28200
    assert b['spatial_readout_calls_training_and_query_max']==56400
    assert 'source_last50_checkpoints' not in b and b['source_last200_checkpoints']==12
    assert b['target_last500_checkpoints']==18 and b['native_steps_max']==109800
    assert b['generator_vjp_calls']==b['generator_gradient_coordinates']==b['target_query_forwards_max']==0
    for key in ('window_cache_constructions_max','hdf5_opens_max','hdf5_slice_calls_max','source_hdf5_sha_max',
        'initial_rows_decoded','closed_loop_episodes','policy_trainable_parameters','context_parameters'):
        assert b[key]==original[key]
    t=cfg['outer_200']['telemetry']
    assert t['extra_norm_reductions_total']==t['extra_norm_reductions_B']+t['extra_norm_reductions_C']==19200
    assert t['extra_gradient_coordinate_visits']==19200*P
    assert all(t[k]==0 for k in ('extra_forwards','extra_autograd_calls','extra_optimizer_updates','extra_data_reads','extra_model_parameters'))


@pytest.mark.parametrize('arm',p.ARMS[1:])
def test_real_blank1499144_one_update_weights_and_adam_exact_and_backbone_frozen(arm):
    from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
    family=json.loads((p.ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    learning=json.loads((p.ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record=spt.build_context_free_spt(family,learning)
    spis={t:spt.instantiate_context_free_spi(record,family,learning,t)[0] for t in p.SOURCES}
    original=spt.make_context_free_abc(record,p.make_science()['policy'],seed=p.SEEDS[0],public_state=None)[arm]
    extended=deepcopy(original);fixed=frozen_hash(original.template)
    old=learner50.ContextFreeFirstOrderLearnerV3(original,probe_task=0)
    new=learner200.ContextFreeOuter200Learner(extended,probe_task=0)
    rng=torch.Generator().manual_seed(7)
    b=dict(agentview_features=torch.randn(1,1,512,4,4,generator=rng),
        eye_in_hand_features=torch.randn(1,1,512,4,4,generator=rng),
        joint_states=torch.zeros(1,1,7),gripper_states=torch.zeros(1,1,2),
        actions=torch.full((1,1,7),.2),valid_mask=torch.ones(1,1,dtype=torch.bool))
    tasks=[LiberoBCMetaTask(spis[t],b,b) for t in (1,3,4,7)]
    a=old.step(tasks,arm);b=new.step(tasks,arm)
    assert {k:b[k] for k in a}==a
    assert tensor_hash(original.state_dict())==tensor_hash(extended.state_dict())
    for left,right in zip(old.optimizer.state.values(),new.optimizer.state.values()):
        assert left.keys()==right.keys() and all(torch.equal(left[k],right[k]) for k in left)
    assert frozen_hash(original.template)==frozen_hash(extended.template)==fixed
    assert all(not q.requires_grad and q.grad is None for q in extended.template.visual_encoder.backbone.parameters())


def test_full_invented2400_9000_updates_and_no_probe_query_reads(tiny,monkeypatch):
    counts=dict(source=0,grad=0,inner=0,pullbacks=0,target=0,tasks=0,updates=0,extra_norms=0,source_forward=0,target_forward=0)
    scope={'kind':'source'}
    old_grad,old_step,old_forward=torch.autograd.grad,torch.optim.Adam.step,TinyPolicy.forward_feature_sequence
    def observed_grad(loss,parameters,**kwargs):
        assert scope['kind']=='source' and kwargs==dict(create_graph=False,allow_unused=False)
        counts['grad']+=1
        return old_grad(loss,parameters,**kwargs)
    def observed_step(self,*args,**kwargs):
        counts[scope['kind']]+=1
        return old_step(self,*args,**kwargs)
    def observed_forward(self,*args):
        counts[scope['kind']+'_forward']+=1
        return old_forward(self,*args)
    monkeypatch.setattr(torch.autograd,'grad',observed_grad)
    monkeypatch.setattr(torch.optim.Adam,'step',observed_step)
    monkeypatch.setattr(TinyPolicy,'forward_feature_sequence',observed_forward)
    query_loader_calls=0
    for probe in (0,1):
        gate=p.SourcePartitionGate(probe);cohorts={};scope['kind']='source'
        for seed in p.SEEDS:
            template=TinyGenerator(p.ARMS[0]);cohorts[seed]={a:deepcopy(template) for a in p.ARMS}
            for arm,g in cohorts[seed].items():g.arm=arm
            initial_A=tensor_hash(cohorts[seed][p.ARMS[0]].state_dict())
            for arm in p.ARMS[1:]:
                generator=cohorts[seed][arm];fixed=frozen_hash(generator.template)
                learner=learner200.ContextFreeOuter200Learner(generator,probe_task=probe)
                tasks=[task(t,support=.03*t,query=.04*t) for t in p.SOURCES if t!=probe]
                for update in range(200):
                    receipt=learner.step(tasks,arm);telemetry=receipt['telemetry']
                    assert learner.completed_updates==update+1 and len(telemetry['tasks'])==4
                    assert [row['task_id'] for row in telemetry['tasks']]==[t for t in p.SOURCES if t!=probe]
                    assert receipt['generator_vjp_calls']==0 and receipt['data_gradient_calls']==8
                    assert telemetry['extra_gradient_norm_reductions']==(4 if arm==p.ARMS[1] else 12)
                    counts['inner']+=receipt['disposable_policy_sgd_updates'];counts['pullbacks']+=receipt['identity_pullbacks']
                    counts['tasks']+=len(telemetry['tasks']);counts['updates']+=1
                    counts['extra_norms']+=telemetry['extra_gradient_norm_reductions']
                    assert all(not isinstance(v,torch.Tensor) for row in telemetry['tasks'] for v in row.values())
                assert frozen_hash(generator.template)==fixed and generator.template.frozen.grad is None
                snapshot=dict(counts);before=tensor_hash(generator.state_dict())
                with pytest.raises(ValueError,match='outer200'):learner.step(tasks,arm)
                assert counts==snapshot and tensor_hash(generator.state_dict())==before
                assert learner.clipping_counts['support_events']==(800 if arm==p.ARMS[1] else 0)
                assert learner.clipping_counts['outer_events']==200
                gate.source_complete(seed,arm,200)
            assert tensor_hash(cohorts[seed][p.ARMS[0]].state_dict())==initial_A
        assert gate.plan_admits(probe,'meta_support','probe_adaptation',0)
        scope['kind']='target'
        for seed in p.SEEDS:
            for arm in p.ARMS:
                generator=cohorts[seed][arm];before=tensor_hash(generator.state_dict());fixed=frozen_hash(generator.template)
                adapted=fixed_target.adapt500(generator,task(probe).spi,lambda _i:batch(.25))
                assert adapted.updates==500 and len(adapted.losses)==500
                assert tensor_hash(generator.state_dict())==before and frozen_hash(adapted.policy)==fixed
                gate.target_complete(seed,arm,500)
                with pytest.raises(PermissionError):gate.plan_admits(probe,'meta_query','probe_readout',30)
        def loader():
            nonlocal query_loader_calls
            query_loader_calls+=1
        with pytest.raises(PermissionError):gate.read(loader,task=probe,role='meta_query',purpose='probe_readout',index=30)
        with pytest.raises(PermissionError):gate.read(loader,task=probe,role='source_initial_0_19',purpose='closed_loop',index=0)
    assert counts==dict(source=2400,grad=19200,inner=4800,pullbacks=9600,target=9000,tasks=9600,
        updates=2400,extra_norms=19200,source_forward=19200,target_forward=9000)
    assert query_loader_calls==0
    fail=p.decision(outcomes());passed=p.decision(outcomes(lambda t,s,a:7 if a==p.ARMS[1] else 6))
    assert fail['passed'] is False and passed['passed'] is True
    if os.environ.get('KECRL_OUTER200_PROOFS')=='1':
        p.write_new(p.LOG/'human-flow.json',dict(new_seeds=list(p.SEEDS),source_updates=counts['source'],
            data_gradient_calls=counts['grad'],inner_SGD=counts['inner'],identity_pullbacks=counts['pullbacks'],
            target_updates=counts['target'],boolean_episodes=360,telemetry_task_records=counts['tasks'],
            telemetry_update_records=counts['updates'],telemetry_extra_norm_reductions=counts['extra_norms'],
            probe_query_loader_calls=0,research_payload_reads=0,real_optimizer_updates=0,real_native_steps=0,
            all_fail_gate_passed=False,exact_boundary_gate_passed=True,
            actual_algorithm_forwards=counts['source_forward']+counts['target_forward']))
