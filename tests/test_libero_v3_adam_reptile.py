"""No research payloads. Exercise the Adam-Reptile mechanics and guards."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_protocol as p
from experiments.audit_libero_v3_adam_reptile_eval import independent_decision
from experiments.run_libero_v3_adam_reptile_eval import rollout_decision
from src.algorithms import libero_bc_adam_reptile_v1 as learning
from test_libero_v3_source_abc_execution import TinyPolicy, tiny_validate
from test_libero_v3_inner_horizon_execution import TinyConstantGenerator


def test_frozen_counts_and_method():
    b = p.budget()
    assert b['source_gradient_by_arm'] == {p.A: 0, p.C: 9600, p.R: 96000, p.W: 35520}
    assert (b['source_outer'], b['source_temporary_adam'], b['source_data_gradients']) == (3600, 124800, 141120)
    assert (b['target_updates'], b['evaluation_episodes'], b['evaluation_native_steps_max']) == (12000, 480, 146400)
    assert p.make_science()['runtime']['training_and_cache_wall_seconds_max'] == 7200
    assert p.make_science()['continuation']['comparisons'] == [p.A, p.C]


def test_fold_barrier_and_sealed_roles():
    gate = e.FoldAccess(0, [])
    for task, role in [(0, 'meta_support'), (0, 'meta_query'), (2, 'meta_support'),
                       (5, 'meta_query'), (1, 'source_initial_0_19'), (1, 'qualification')]:
        with pytest.raises(PermissionError):
            gate.admit(task, role)
    for seed in p.SEEDS:
        for arm in p.ARMS[1:]:
            gate.complete('source', seed, arm)
    gate.admit(0, 'meta_support')
    with pytest.raises(PermissionError):
        gate.admit(0, 'meta_query')


def test_reptile_fresh_adam_and_true_weight_pull(monkeypatch):
    monkeypatch.setattr(learning, 'validate_policy', tiny_validate)
    torch.manual_seed(17)
    template = TinyPolicy()
    candidate = TinyConstantGenerator(template, p.parent.ARMS[3])
    tasks = [SimpleNamespace(parameter_binding={'task_id': idx}) for idx in (1, 3, 4, 7)]
    old = {n: val.detach().clone() for n, val in tiny_validate(template)}
    seen = []

    def loss(model, label):
        seen.append(label)
        return sum((w-label).square().mean() for _, w in tiny_validate(model))

    monkeypatch.setattr(learning, 'bc_loss_v3', loss)
    labels = lambda task, index: (task.parameter_binding['task_id'] + index) / 30.
    expected = [deepcopy(template) for _ in tasks]
    for task, temp in zip(tasks, expected):
        route = tiny_validate(temp)
        opt = torch.optim.Adam([v for _, v in route], **learning.ADAM)
        for i in range(20):
            opt.zero_grad(set_to_none=True)
            loss(temp, labels(task, i)).backward()
            torch.nn.utils.clip_grad_norm_([v for _, v in route], 1.)
            opt.step()
        assert all(int(state['step']) == 20 for state in opt.state.values())
    seen.clear()
    before_frozen = e.previous.frozen_hash(candidate.template)
    direct = lambda call: call()
    receipt = learning.reptile_step(candidate, tasks, labels, learn=direct,
                                    inner_step=direct, update=direct)
    assert len(seen) == 80
    for n, val in tiny_validate(candidate.template):
        result = old[n].clone()
        result.add_(sum(dict(tiny_validate(temp))[n].detach() - old[n] for temp in expected)/4, alpha=.25)
        assert torch.equal(val, result)
    assert receipt['outer_displacement'] > 0
    assert all(x['cumulative_path_length'] >= x['net_displacement'] > 0 for x in receipt['tasks'])
    assert e.previous.frozen_hash(candidate.template) == before_frozen


@pytest.mark.parametrize('winner', [None, p.R, p.W])
def test_independent_continue_gate(winner):
    rows = [dict(job, success=job['arm'] == winner and job['initial_state_index'] < 2) for job in p.jobs()]
    result = p.decision(rows)
    assert result == independent_decision(rows)
    assert result == rollout_decision([dict(row, terminal_step=300) for row in rows])
    assert result['passing_candidates'] == ([winner] if winner else [])
    assert result['validation_authorized'] is False
    assert result['heldout_authorized'] is False
    assert result['qualification_authorized'] is False


def test_aggregate_gain_cannot_override_seed_regression():
    rows = [dict(job, success=(job['arm'] == p.R and job['seed'] != p.SEEDS[0])
                or (job['arm'] == p.C and job['seed'] == p.SEEDS[0])) for job in p.jobs()]
    result = p.decision(rows)
    assert result == independent_decision(rows)
    assert result['comparisons'][p.R][p.C]['net'] >= 6
    assert result['passing_candidates'] == []
