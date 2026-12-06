"""Blank v3, invented causal windows and full-count scalar execution only."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments import libero_v3_inner_horizon_protocol as p
from experiments import libero_v3_inner_horizon_synthetic as human
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as algorithm
from src.algorithms import libero_bc_fomaml_context_free_outer200 as legacy
from src.algorithms import libero_bc_fomaml_v3 as fixed_target
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask, LiberoBCFOMAMLConfig
from src.skills import libero_pick_place_spt_context_free_v3 as spt


@pytest.fixture(autouse=True)
def zero_research_access():
    torch.set_num_threads(1)
    with human.zero_payload_guard():
        yield


@pytest.fixture
def scalar(monkeypatch):
    for module in (algorithm, legacy, fixed_target):
        monkeypatch.setattr(module, 'validate_policy', human.scalar_validate)


def scalar_task(task=1, support=.2, query=.3):
    return LiberoBCMetaTask(SimpleNamespace(parameter_binding={'task_id':task}),
                           human.scalar_batch(support), human.scalar_batch(query))


def same_state(left, right):
    if isinstance(left, torch.Tensor):
        assert left.dtype == right.dtype and torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            same_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            same_state(a, b)
    else:
        assert left == right


def tensor_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def test_exact_protocol_and_counted_budget():
    cfg = p.make_science()
    p.assert_fixed_method(cfg)
    assert cfg['seeds'] == [2026120101, 2026120102, 2026120103]
    assert not set(p.SEEDS) & set(p.OLD_SEEDS)
    assert cfg['execution_authorized'] is False and cfg['scientific_frozen'] is False
    assert cfg['current_payload_reads'] == cfg['current_training_updates'] == cfg['current_native_steps'] == 0
    assert cfg['source_optimizer']['support_minibatch_rule'].startswith('same8')
    assert cfg['adaptation']['updates_per_final_policy'] == 500
    assert cfg['source_endpoints'] == 'last200_only' and cfg['target_endpoints'] == 'last500_only'
    b = p.budget()
    assert b['source_outer_optimizer_updates'] == 2*3*3*200 == 3600
    assert b['source_data_gradient_calls'] == 2*3*200*4*(2+6+2) == 48000
    assert b['disposable_source_sgd_updates'] == 2*3*200*4*(1+5) == 28800
    assert b['identity_pullback_vectors'] == 2*3*200*4*3 == 14400
    assert b['target_adaptation_updates'] == 2*3*4*500 == 12000
    assert b['training_forwards'] == 48000+12000
    assert b['source_last200_checkpoints'] == 18 and b['target_last500_checkpoints'] == 24
    assert b['evaluation_episodes'] == len(p.episodes()) == 480
    assert b['evaluation_native_steps_max'] == 480*305
    assert b['source_gradient_coordinates'] == 48000*1499144
    assert b['telemetry_inner_support_records'] == 4800+24000+4800
    assert b['telemetry_extra_gradient_norm_reductions'] == 4800+4800+14400
    assert not hasattr(p, 'freeze')  # A protocol draft must not imply a frozen closure.


@pytest.mark.parametrize('field', [
    'arms', 'seeds', 'policy', 'architecture', 'context', 'adaptation', 'source_optimizer',
    'sampling', 'runtime', 'closed_loop', 'continuation', 'budgets', 'execution_authorized',
    'scientific_frozen', 'probes', 'inputs', 'source_query_role',
])
def test_any_unplanned_protocol_change_rejected(field):
    cfg = p.make_science()
    cfg[field] = None
    with pytest.raises(ValueError, match='definition changed'):
        p.assert_fixed_method(cfg)


@pytest.mark.parametrize('bad', [0, -1, True, 1.0, '1'])
def test_parameter_profiles_are_strict_positive_integers(bad):
    with pytest.raises(ValueError):
        p.budget(bad)


@pytest.mark.parametrize('probe', p.PROBES)
def test_fold_barriers_exact_receipts_roles_and_no_payload_authority(probe):
    gate = p.SourcePartitionGate(probe)
    with pytest.raises(PermissionError):
        gate.plan_admits(probe, 'meta_support', 'probe_adaptation', 0)
    for seed in p.SEEDS:
        for arm in p.ARMS[1:]:
            for task in p.SOURCES:
                if task != probe:
                    assert gate.plan_admits(task, 'meta_support', 'source_update', 0)
                    assert gate.plan_admits(task, 'meta_query', 'source_update', 49)
            gate.source_complete(seed, arm, 200)
    assert len(gate.source_completed) == 9
    with pytest.raises(ValueError):
        gate.source_complete(p.SEEDS[0], p.B1, 200)
    assert gate.plan_admits(probe, 'meta_support', 'probe_adaptation', 29)
    called = []
    with pytest.raises(PermissionError, match='execution binding'):
        gate.read(lambda: called.append(True), task=probe, role='meta_support',
                  purpose='probe_adaptation', index=0)
    for seed in p.SEEDS:
        for arm in p.ARMS:
            gate.target_complete(seed, arm, 500)
    assert len(gate.target_completed) == 12
    assert gate.plan_admits(probe, 'source_initial_0_19', 'closed_loop', 19)
    with pytest.raises(PermissionError, match='execution binding'):
        gate.read(lambda: called.append(True), task=probe, role='source_initial_0_19',
                  purpose='closed_loop', index=19)
    with pytest.raises(PermissionError):
        gate.plan_admits(1-probe, 'meta_support', 'source_update', 0)
    assert not called


@pytest.mark.parametrize('task', [2, 5, 6, 8, 9, True, -1])
def test_sealed_tasks_rejected_before_loader(task):
    with pytest.raises(PermissionError):
        p.SourcePartitionGate(0).read(lambda: pytest.fail('payload opened'), task=task,
                                      role='meta_support', purpose='source_update', index=0)


@pytest.mark.parametrize('role,index', [
    ('meta_query', 30), ('qualification', 0), ('reserved', 0), ('final', 0),
    ('meta_support', -1), ('meta_support', 30), ('meta_support', True),
    ('source_initial_0_19', 20),
])
def test_probe_query_and_forbidden_rows(role, index):
    gate = p.SourcePartitionGate(0)
    for seed in p.SEEDS:
        for arm in p.ARMS[1:]:
            gate.source_complete(seed, arm, 200)
    with pytest.raises(PermissionError):
        gate.plan_admits(0, role, 'probe_adaptation', index)


@pytest.mark.parametrize('seed', p.SEEDS)
@pytest.mark.parametrize('probe', p.PROBES)
def test_schedule_is_paired_reproducible_and_does_not_touch_global_rng(seed, probe):
    before = torch.random.get_rng_state().clone()
    sizes = human.window_sizes(probe)
    plan = p.schedule(seed, probe, sizes, source=True)
    assert plan == p.schedule(seed, probe, sizes, source=True) and len(plan) == 200
    generator = torch.Generator().manual_seed(seed + probe*100000 + 1000003)
    for key in sorted(sizes, key=lambda k:(int(k.split(':')[0]),
                      ['meta_support','meta_query'].index(k.split(':')[1]))):
        assert plan[0][key] == torch.randint(sizes[key], (8,), generator=generator).tolist()
    target = p.schedule(seed, probe, {'support':29+probe}, source=False)
    assert len(target) == 500
    assert target == p.schedule(seed, probe, {'support':29+probe}, source=False)
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize('arm', p.ARMS[1:])
def test_independent_analytic_task_gradient_and_same_support_reuse(arm, scalar, monkeypatch):
    generator = human.ScalarGenerator(arm)
    learner = algorithm.InnerHorizonLearner(generator, arm=arm, probe_task=0)
    task = scalar_task()
    calls, batches = [], []
    original_grad, original_loss = torch.autograd.grad, algorithm.bc_loss_v3
    def observe_grad(loss, route, **kwargs):
        assert kwargs['create_graph'] is False and kwargs['allow_unused'] is False
        assert all(x.requires_grad for x in route)
        calls.append(len(route))
        return original_grad(loss, route, **kwargs)
    def observe_loss(policy, batch):
        batches.append(id(batch))
        return original_loss(policy, batch)
    monkeypatch.setattr(torch.autograd, 'grad', observe_grad)
    monkeypatch.setattr(algorithm, 'bc_loss_v3', observe_loss)
    result, receipt = learner.task_gradients(task, arm)
    k = algorithm.INNER_STEPS[arm]
    adapted = .1
    for _ in range(k):
        adapted -= .001*2*(adapted-.2)
    expected = 2*(adapted-.3) if k else (2*(.1-.2)+2*(.1-.3))/2
    assert float(result[0]) == pytest.approx(expected, abs=2e-12)
    if k:
        assert abs(float(result[0])-expected*(1-2*.001)**k) > 1e-5
    assert batches == [id(task.support)]*max(1,k)+[id(task.query)]
    assert len(calls) == receipt['data_gradient_calls'] == max(1,k)+1
    assert receipt['disposable_policy_sgd_updates'] == k
    assert receipt['generator_vjp_calls'] == 0 and receipt['identity_pullbacks'] == 1
    assert all(x.grad_fn is None and not x.requires_grad for x in result)
    assert float(generator.template.weight.detach()) == .1
    assert generator.template.weight.grad is None and generator.template.frozen.grad is None


def test_clipping_is_recomputed_at_each_of_five_iterates(scalar):
    generator = human.ScalarGenerator(p.B5, value=3.)
    learner = algorithm.InnerHorizonLearner(generator, arm=p.B5, probe_task=0)
    result, receipt = learner.task_gradients(scalar_task(support=-.8, query=.2), p.B5)
    theta = 3.
    for row in receipt['telemetry']['inner']:
        gradient = 2*(theta+.8)
        scale = min(1/(abs(gradient)+1e-6),1.)
        assert row['support_loss'] == pytest.approx((theta+.8)**2, abs=2e-12)
        assert row['clip_scale'] == pytest.approx(scale, abs=2e-12)
        assert row['clipped']
        theta -= .001*gradient*scale
    assert float(result[0]) == pytest.approx(2*(theta-.2), abs=2e-12)


@pytest.mark.parametrize('arm', [p.B1, p.C])
@pytest.mark.parametrize('seed', p.SEEDS)
def test_full200_matches_legacy_parameters_and_Adam_bytes(arm, seed, scalar):
    new = human.ScalarGenerator(arm, human.initial_value(seed))
    old = deepcopy(new)
    learner = algorithm.InnerHorizonLearner(new, arm=arm, probe_task=0)
    historical = legacy.ContextFreeOuter200Learner(old, probe_task=0)
    plan = p.schedule(seed, 0, human.window_sizes(0), source=True)
    for row in plan:
        tasks = human.tasks_for(0, row)
        learner.step(tasks, arm)
        historical.step(tasks, algorithm.BASE_ARMS[arm])
    same_state(new.state_dict(), old.state_dict())
    same_state(learner.optimizer.state_dict(), historical.optimizer.state_dict())
    assert learner.clipping_counts == historical.clipping_counts
    assert learner.telemetry_extra_norm_reductions == historical.telemetry_extra_norm_reductions
    before = deepcopy(new.state_dict())
    with pytest.raises(ValueError, match='outer200 exhausted'):
        learner.step(human.tasks_for(0, plan[0]), arm)
    same_state(before, new.state_dict())


def test_entire_meta_batch_validated_before_any_forward_or_update(scalar, monkeypatch):
    generator = human.ScalarGenerator(p.B5)
    learner = algorithm.InnerHorizonLearner(generator, arm=p.B5, probe_task=0)
    monkeypatch.setattr(human.ScalarPolicy, 'forward_feature_sequence',
                        lambda *_a,**_k:pytest.fail('forward before prevalidation'))
    with pytest.raises(PermissionError):
        learner.step(tuple(scalar_task(task=t) for t in (1,3,4,2)),p.B5)
    assert learner.completed_updates == 0 and not learner.optimizer.state


@pytest.mark.parametrize('change', ['horizon','route','arm'])
def test_horizon_and_parameter_route_mutation_fail_closed(change, scalar):
    generator = human.ScalarGenerator(p.B5)
    learner = algorithm.InnerHorizonLearner(generator, arm=p.B5, probe_task=0)
    if change == 'horizon':
        learner.inner_steps = 4
    elif change == 'route':
        generator.template.weight = nn.Parameter(torch.tensor(.2,dtype=torch.float64))
    else:
        generator.arm = algorithm.BASE_ARMS[p.C]
    with pytest.raises(ValueError):
        learner.task_gradients(scalar_task(),p.B5)
    assert learner.completed_updates == 0 and not learner.optimizer.state


@pytest.mark.parametrize('arm', [p.A, 'B_fomaml', 'B6', None])
def test_fixed_arm_and_unknown_learners_rejected(arm):
    with pytest.raises(ValueError):
        algorithm.InnerHorizonLearner(human.ScalarGenerator(p.A), arm=arm, probe_task=0)


def test_rate_change_rejected():
    with pytest.raises(ValueError):
        algorithm.InnerHorizonLearner(human.ScalarGenerator(p.B5),arm=p.B5,probe_task=0,
                                     config=LiberoBCFOMAMLConfig(inner_lr=.002))


@pytest.mark.parametrize('seed',p.SEEDS)
def test_real_blank1499144_four_arm_pairing_and_K5_frozen_backbone(seed):
    family = json.loads((p.ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    learning = json.loads((p.ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record = spt.build_context_free_spt(family,learning)
    cfg = p.make_science()
    cohort = algorithm.make_horizon_cohort(record,cfg['policy'],seed=seed,public_state=None)
    assert tuple(cohort) == p.ARMS
    hashes = [tensor_hash(x) for x in cohort.values()]
    assert len(set(hashes)) == 1
    pointers = []
    for generator in cohort.values():
        route = generator.generator_route()
        assert sum(x.numel() for _,x in route) == 1499144
        assert not hasattr(generator,'context_to_action_head')
        pointers.append({x.data_ptr() for x in generator.parameters()})
    assert all(not pointers[i]&pointers[j] for i in range(4) for j in range(i))
    spi = spt.instantiate_context_free_spi(record,family,learning,1)[0]
    rng = torch.Generator().manual_seed(91)
    batch = dict(
        agentview_features=torch.randn(1,2,512,4,4,generator=rng),
        eye_in_hand_features=torch.randn(1,2,512,4,4,generator=rng),
        joint_states=torch.zeros(1,2,7),gripper_states=torch.zeros(1,2,2),
        actions=torch.full((1,2,7),.2),valid_mask=torch.tensor([[True,False]]))
    learner = algorithm.InnerHorizonLearner(cohort[p.B5],arm=p.B5,probe_task=0)
    gradients,receipt = learner.task_gradients(LiberoBCMetaTask(spi,batch,batch),p.B5)
    assert receipt['data_gradient_calls'] == 6 and receipt['disposable_policy_sgd_updates'] == 5
    assert sum(x.numel() for x in gradients) == 1499144
    assert float(gradients[0].abs().sum()) > 0
    assert [tensor_hash(x) for x in cohort.values()] == hashes
    assert all(x.grad is None and not x.requires_grad for x in
               cohort[p.B5].template.visual_encoder.backbone.parameters())


@pytest.mark.parametrize('cap_name,cap',[
    ('source_data_gradient_calls',0),('disposable_source_sgd_updates',4),
])
def test_global_caps_reject_before_gradient_or_fifth_SGD_and_never_commit_source(
        cap_name,cap,scalar):
    caps=human.scalar_caps()
    caps[cap_name]=cap
    ledger=human.Ledger(caps)
    generator=human.ScalarGenerator(p.B5)
    learner=algorithm.InnerHorizonLearner(generator,arm=p.B5,probe_task=0)
    with human.observed_operations(ledger,{'stage':'source'}):
        with pytest.raises(RuntimeError,match='operation cap exceeded'):
            learner.step(tuple(scalar_task(task=t) for t in (1,3,4,7)),p.B5)
    assert ledger.counts[cap_name]==dict(attempted=cap,completed=cap)
    assert learner.completed_updates==0 and not learner.optimizer.state
    assert float(generator.template.weight.detach())==.1


def outcomes(deltas=None):
    deltas = deltas or [[1,1,1],[1,1,1]]
    return [dict(job,success=job['initial_state_index'] < (
        10+deltas[p.PROBES.index(job['probe_task'])][p.SEEDS.index(job['seed'])]
        if job['arm']==p.B5 else 19 if job['arm']==p.B1 else 10)) for job in p.episodes()]


@pytest.mark.parametrize('deltas,passed', [
    ([[1,1,1],[1,1,1]],True),  # Exact +6; losing to B1 does not select the primary gate.
    ([[-1,-1,-1],[3,3,3]],True),  # Exact -3/probe.
    ([[-1,-1,-2],[3,3,4]],False),  # -4/probe, same +6 overall.
    ([[3,0,0],[3,0,0]],False),  # Only one strict seed win.
    ([[-1,2,2],[0,2,2]],False),  # Negative seed despite positive overall.
    ([[1,1,0],[1,1,1]],False),  # +5 is below threshold.
])
def test_original_primary_gates_and_horizon_descriptive_only(deltas,passed):
    result = p.decision(outcomes(deltas))
    assert result['passed'] is passed
    assert result['horizon_descriptive']['net'] < 0
    assert not any(result[k] for k in ('validation_authorized','heldout_authorized',
                                     'qualification_authorized','active_SPT_updated','Knowledge_updated'))


@pytest.mark.parametrize('malformation', ['missing','duplicate','order','bool','extra'])
def test_complete480_typed_unique_ordered_outcomes_required(malformation):
    rows = outcomes()
    if malformation == 'missing':rows.pop()
    elif malformation == 'duplicate':rows[1]=deepcopy(rows[0])
    elif malformation == 'order':rows[0],rows[1]=rows[1],rows[0]
    elif malformation == 'bool':rows[0]['success']=1
    else:rows[0]['unplanned']=True
    with pytest.raises(ValueError):
        p.decision(rows)


@pytest.fixture(scope='module')
def full_flow(tmp_path_factory):
    path = tmp_path_factory.mktemp('inner-horizon')/'flow'
    completion = human.run_flow(path)
    return path,completion


def test_full3600_12000_480_flow_and_fresh_independent_CPU_audit(full_flow):
    path,completion = full_flow
    primary = json.loads((path/'synthetic-primary.json').read_text())
    audit = json.loads((path/'synthetic-audit.json').read_text())
    assert completion['status']=='complete_independently_audited_invented_horizon_flow'
    assert audit['primary_pid']!=audit['audit_pid'] and audit['checks']>100000
    assert audit['model_forwards']==audit['autograd_calls']==audit['optimizer_steps']==0
    assert len(primary['source'])==18 and len(primary['target'])==24
    assert not primary['decision']['passed']
    assert all(completion[k]==0 for k in
               ('research_payload_reads','research_payload_SHA','real_native_steps','real_policy_updates'))
    for key,value in human.scalar_caps().items():
        assert primary['ledger']['counts'][key]==dict(attempted=value,completed=value)
    with pytest.raises(FileExistsError):
        human.run_flow(path)


@pytest.mark.parametrize('field', ['receipt','target','ledger','initial'])
def test_independent_audit_rejects_corrupted_synthetic_accounting(full_flow,field):
    record=json.loads((full_flow[0]/'synthetic-primary.json').read_text())
    if field=='receipt':record['source_trace'][0]['receipt']['data_gradient_calls']+=1
    elif field=='target':record['target'][0]['weight']+=.001
    elif field=='ledger':record['ledger']['counts']['source_data_gradient_calls']['completed']-=1
    else:record['target'][0]['initial']+=.001
    with pytest.raises(ValueError):
        human.analytic_audit(record)
