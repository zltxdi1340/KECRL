"""Blank full v3 networks/invented tasks only; payload opens/downloads denied."""
from copy import deepcopy
import builtins
import hashlib
import io
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from src.skills.libero_pick_place_spt_v3 import (
    ARMS, POLICY_PARAMETERS, CONTEXT_PARAMETERS, GENERATOR_PARAMETERS, build_v3_spt,
    instantiate_v3_spi, make_v3_abc_generators, trainable_named, validate_policy,
)
from src.skills.libero_pick_place_spt import instantiate_libero_pick_place_spi
from src.algorithms.libero_bc_fomaml_v3 import (
    LiberoBCFirstOrderLearnerV3, LiberoBCFOMAMLConfig, LiberoBCMetaTask, bc_loss_v3, adapt500,
)

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def deny_research_payloads(monkeypatch):
    def forbidden(*_a, **_k):
        pytest.fail('research payload or download attempted')
    monkeypatch.setattr(torch, 'load', forbidden)
    monkeypatch.setattr(torch.hub, 'load_state_dict_from_url', forbidden)
    original_open, original_io = builtins.open, io.open
    def checked(opener):
        def call(path, *args, **kwargs):
            if isinstance(path, (str, Path)) and Path(path).suffix.lower() in ['.pt', '.pth', '.npz', '.npy', '.hdf5', '.h5', '.pruned_init']:
                forbidden()
            return opener(path, *args, **kwargs)
        return call
    monkeypatch.setattr(builtins, 'open', checked(original_open))
    monkeypatch.setattr(io, 'open', checked(original_io))


def metadata():
    family = json.loads((ROOT / 'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    learning = json.loads((ROOT / 'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    policy = {**learning['policy'], 'memory_mode': 'cnn_only'}
    record = build_v3_spt(family, learning)
    return family, learning, policy, record


def fixture():
    family, learning, policy, record = metadata()
    arms = make_v3_abc_generators(record, policy, seed=371)
    spis = {t: instantiate_v3_spi(record, family, learning, t)[0] for t in [0, 1, 7]}
    return arms, spis


def digest(values):
    h = hashlib.sha256()
    for name, value in sorted(values.items()):
        h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def frozen_digest(policy):
    active = {n for n, _ in trainable_named(policy)}
    return digest({n: v for n, v in policy.state_dict().items() if n not in active})


def batch(target=.2, *, pixels=False):
    g = torch.Generator().manual_seed(900)
    out = dict(joint_states=torch.randn(1, 2, 7, generator=g), gripper_states=torch.randn(1, 2, 2, generator=g),
        actions=torch.full((1, 2, 7), target), valid_mask=torch.tensor([[True, False]]))
    if pixels:
        out.update(agentview_rgb=torch.randint(256, (1, 2, 3, 128, 128), generator=g, dtype=torch.uint8),
            eye_in_hand_rgb=torch.randint(256, (1, 2, 3, 128, 128), generator=g, dtype=torch.uint8))
    else:
        out.update(agentview_features=torch.randn(1, 2, 512, 4, 4, generator=g),
            eye_in_hand_features=torch.randn(1, 2, 512, 4, 4, generator=g))
    return out


def test_exact_three_arm_capacity_initialization_rng_and_instance_isolation():
    state = torch.get_rng_state().clone()
    arms, spis = fixture()
    assert torch.equal(state, torch.get_rng_state())
    assert CONTEXT_PARAMETERS == 1799 * 11 == 19789
    assert GENERATOR_PARAMETERS == 1518933
    hashes = []
    instances = []
    for arm, spt in arms.items():
        assert sum(p.numel() for _, p in trainable_named(spt.template)) == POLICY_PARAMETERS
        assert sum(p.numel() for _, p in spt.generator_route()) == GENERATOR_PARAMETERS
        assert sum(p.numel() for p in spt.template.parameters()) == 12675656
        assert spt.arm == arm and spt.template.fusion[0].in_features == 268
        hashes.append(digest(spt.state_dict()))
        instances.append(spt.instantiate(spis[0]).policy)
    assert len(set(hashes)) == 1
    pointers = [dict(m.named_parameters())['fusion.0.weight'].data_ptr() for m in instances]
    assert len(set(pointers)) == 3
    before = digest(arms[ARMS[0]].state_dict())
    with torch.no_grad():
        instances[0].fusion[0].weight.add_(1.)
    assert digest(arms[ARMS[0]].state_dict()) == before
    assert digest(instances[1].state_dict()) == digest(instances[2].state_dict())


@pytest.mark.parametrize('arm', ARMS[1:])
def test_pixel_source_inner_outer_freeze_bn_and_all_trainable_routes(arm):
    arms, spis = fixture(); spt = arms[arm]
    learner = LiberoBCFirstOrderLearnerV3(spt, probe_task=1)
    frozen = digest(spt.template.visual_encoder.backbone.state_dict())
    original_A = digest(arms[ARMS[0]].state_dict())
    features = []; instances = []
    # Instantiated policies are deep copies; hook the deepcopy-compatible module class.
    cls = type(spt.template.visual_encoder)
    original_encode = cls.encode_frozen
    def checked(self, images):
        assert not self.backbone.training
        output = original_encode(self, images)
        features.append((output.requires_grad, output.grad_fn))
        return output
    from unittest.mock import patch
    instantiate = spt.instantiate
    def captured(spi):
        instance = instantiate(spi)
        instances.append((instance.policy, frozen_digest(instance.policy)))
        return instance
    with patch.object(cls, 'encode_frozen', checked), patch.object(spt, 'instantiate', captured):
        result = learner.step((LiberoBCMetaTask(spis[0], batch(.5, pixels=True), batch(-.2, pixels=True)),
            LiberoBCMetaTask(spis[7], batch(-.4, pixels=True), batch(.7, pixels=True))), arm)
    assert len(features) == 8 and all(not needs and node is None for needs, node in features)
    assert result['data_gradient_calls'] == 4 and result['generator_vjp_calls'] == 2
    assert result['disposable_policy_sgd_updates'] == (2 if arm == ARMS[1] else 0)
    assert frozen == digest(spt.template.visual_encoder.backbone.state_dict())
    assert original_A == digest(arms[ARMS[0]].state_dict())
    assert len(instances) == 2 and all(before == frozen_digest(policy) for policy, before in instances)
    backbone_ids = {id(p) for p in spt.template.visual_encoder.backbone.parameters()}
    assert not backbone_ids & {id(p) for group in learner.optimizer.param_groups for p in group['params']}
    assert all(p.grad is None for p in spt.template.visual_encoder.backbone.parameters())
    assert spt.template.visual_encoder.projection.channel_projection.weight.grad.abs().sum() > 0
    assert spt.template.fusion[0].weight.grad.abs().sum() > 0
    assert spt.template.action_head.weight.grad.abs().sum() > 0


def test_two_task_analytic_FO_pullback_excludes_inner_hessian():
    arms, spis = fixture(); spt = arms[ARMS[1]]
    with torch.no_grad():
        for _, parameter in spt.generator_route():parameter.zero_()
    config = LiberoBCFOMAMLConfig(inner_lr=.1, gradient_clip_norm=1e6)
    learner = LiberoBCFirstOrderLearnerV3(spt, probe_task=1, config=config)
    tasks = [LiberoBCMetaTask(spis[t], batch(s), batch(q)) for t, s, q in [(0, .8, .2), (7, -.4, -.7)]]
    expected = []
    for task, s, q in zip(tasks, [.8, -.4], [.2, -.7]):
        actual, _ = learner.task_gradients(task, ARMS[1]); named = dict(zip((n for n, _ in learner.route), actual))
        b = torch.tensor(.1 * 2 * s / 7)
        g = 2 * (b.tanh() - q) * (1 - b.tanh().square()) / 7
        torch.testing.assert_close(named['template.action_head.bias'], g.expand(7))
        hessian_version = g * (1 - .1 * 2 / 7)
        assert abs(float(g - hessian_version)) > 1e-4
        context = torch.tensor(task.spi.initialization_state['context'])
        head = torch.cat((torch.zeros(7 * 256), g.expand(7)))
        torch.testing.assert_close(named['context_to_action_head.weight'], head[:, None] * context[None])
        expected.append(actual)
    learner.step(tuple(tasks), ARMS[1])
    for (_, parameter), a, b in zip(learner.route, *expected):
        torch.testing.assert_close(parameter.grad, (a + b) / 2)


def test_pooled_gradient_matches_direct_differentiable_generator_and_mask7N():
    arms, spis = fixture(); spt = arms[ARMS[2]]
    with torch.no_grad():spt.context_to_action_head.weight.fill_(.003)
    task = LiberoBCMetaTask(spis[0], batch(-.3), batch(.6))
    learner = LiberoBCFirstOrderLearnerV3(spt, probe_task=1)
    actual, _ = learner.task_gradients(task, ARMS[2])
    parameters = dict(trainable_named(spt.template))
    parameters['action_head.weight'], parameters['action_head.bias'] = spt.generated_action_head_parameters(spis[0])
    class Wrapper(nn.Module):
        def __init__(self):super().__init__(); self.policy = spt.template
        def forward(self, b):return bc_loss_v3(self.policy, b)
    wrapper = Wrapper()
    loss = sum(torch.func.functional_call(wrapper, {'policy.' + k: v for k, v in parameters.items()}, (b,)) / 2
        for b in [task.support, task.query])
    expected = torch.autograd.grad(loss, tuple(p for _, p in learner.route), allow_unused=False)
    for a, b in zip(actual, expected):torch.testing.assert_close(a, b)
    b = batch(.4); b['actions'][:, 1] = 1e6
    assert bc_loss_v3(spt.template, b) == bc_loss_v3(spt.template, batch(.4))


def test_generator_Jacobian_directional_finite_difference_with_fixed_query_gradient():
    arms, spis = fixture(); spt = arms[ARMS[1]]
    learner = LiberoBCFirstOrderLearnerV3(spt, probe_task=1)
    task = LiberoBCMetaTask(spis[0], batch(.7), batch(-.2))
    values, _ = learner.task_gradients(task, ARMS[1])
    named = dict(zip((n for n, _ in learner.route), values))
    policy = spt.instantiate(spis[0]).policy
    route = validate_policy(policy)
    support = torch.autograd.grad(bc_loss_v3(policy, task.support), tuple(p for _, p in route))
    norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in support]))
    scale = min(1., 1. / (float(norm) + 1e-6))
    with torch.no_grad():
        for (_, parameter), g in zip(route, support):parameter.add_(g, alpha=-.001 * scale)
    gw, gb = torch.autograd.grad(bc_loss_v3(policy, task.query), (policy.action_head.weight, policy.action_head.bias))
    chosen = int(torch.nonzero(torch.tensor(spis[0].initialization_state['context']))[0])
    row = spt._action_head_weight_size
    coordinate = spt.context_to_action_head.weight
    original = float(coordinate[row, chosen]); eps = .001
    def surrogate(offset):
        with torch.no_grad():coordinate[row, chosen] = original + offset
        w, b = spt.generated_action_head_parameters(spis[0])
        return float((w * gw.detach()).sum() + (b * gb.detach()).sum())
    finite = (surrogate(eps) - surrogate(-eps)) / (2 * eps)
    with torch.no_grad():coordinate[row, chosen] = original
    assert finite == pytest.approx(float(named['context_to_action_head.weight'][row, chosen]), abs=2e-5, rel=1e-3)


def test_all_arms_actual500_Adam_cached_fit_shared_batches_and_frozen_state(tmp_path):
    arms, spis = fixture(); b = batch(.3)
    outputs = []; orders = []
    for arm in ARMS:
        spt = arms[arm]; reference = digest(spt.state_dict()); frozen = frozen_digest(spt.template)
        columns = spt.template.fusion[0].weight[:, -3:].detach().clone()
        seen = []
        result = adapt500(spt, spis[0], lambda step: (seen.append(step) or b))
        assert result.updates == len(result.losses) == 500 and seen == list(range(500))
        assert digest(spt.state_dict()) == reference
        assert frozen_digest(result.policy) == frozen
        assert torch.equal(result.policy.fusion[0].weight[:, -3:], columns)
        assert all(int(v['step']) == 500 for v in result.optimizer.state.values())
        for parameter, values in result.optimizer.state.items():
            if parameter is result.policy.fusion[0].weight:
                assert torch.count_nonzero(values['exp_avg'][:, -3:]) == torch.count_nonzero(values['exp_avg_sq'][:, -3:]) == 0
        frozen_ids = {id(p) for p in result.policy.visual_encoder.backbone.parameters()}
        assert not frozen_ids & {id(p) for p in result.optimizer.state}
        outputs.append((digest(result.policy.state_dict()), result.losses)); orders.append(seen)
    assert outputs[0] == outputs[1] == outputs[2] and orders[0] == orders[1] == orders[2]
    (tmp_path / 'v3-adapt500-human.json').write_text(json.dumps(dict(status='invented_full_v3_ABC500_verified',
        target_updates=1500, arms=3, updates_per_policy=500, policy_parameters=1499144,
        generator_parameters=1518933, full_frozen_state_exact=True, shared_batch_and_losses=True,
        original_research_payload_reads=0, native_steps=0)))


@pytest.mark.parametrize('bad', ['EEF', 'mixed', 'attached_features', 'empty_mask', 'action_nan'])
def test_loss_rejects_unapproved_or_invalid_inputs(bad):
    arms, _ = fixture(); b = batch()
    if bad == 'EEF':b['ee_pos'] = torch.zeros(1, 2, 3)
    if bad == 'mixed':b.update(agentview_rgb=torch.zeros(1, 2, 3, 128, 128, dtype=torch.uint8), eye_in_hand_rgb=torch.zeros(1, 2, 3, 128, 128, dtype=torch.uint8))
    if bad == 'attached_features':b['agentview_features'].requires_grad_(True)
    if bad == 'empty_mask':b['valid_mask'].zero_()
    if bad == 'action_nan':b['actions'].fill_(float('nan'))
    with pytest.raises(ValueError):bc_loss_v3(arms[ARMS[0]].template, b)


@pytest.mark.parametrize('task_id', [2, 6, 5, 8, 9])
def test_non_source_SPI_and_updates_refused_before_mutation(task_id):
    arms, spis = fixture(); family, learning, _, record = metadata()
    with pytest.raises(PermissionError):instantiate_v3_spi(record, family, learning, task_id)
    forged, _ = instantiate_libero_pick_place_spi(record, family, learning, task_id)
    spt = arms[ARMS[1]]; before = digest(spt.state_dict())
    learner = LiberoBCFirstOrderLearnerV3(spt, probe_task=1)
    with pytest.raises(PermissionError):learner.step((LiberoBCMetaTask(forged, {}, {}),), ARMS[1])
    assert not learner.optimizer.state and digest(spt.state_dict()) == before


@pytest.mark.parametrize('bad', ['A_source_update', 'probe_update', 'unfrozen_backbone', 'replaced_route', 'nonfinite', 'outer_cap'])
def test_bad_routes_roles_and_nonfinite_source_leave_candidate_unchanged(bad):
    arms, spis = fixture(); spt = arms[ARMS[1]]
    if bad == 'A_source_update':
        with pytest.raises(ValueError):LiberoBCFirstOrderLearnerV3(arms[ARMS[0]], probe_task=1)
        return
    learner = LiberoBCFirstOrderLearnerV3(spt, probe_task=1)
    task = LiberoBCMetaTask(spis[1] if bad == 'probe_update' else spis[0], batch(), batch())
    if bad == 'unfrozen_backbone':next(spt.template.visual_encoder.backbone.parameters()).requires_grad_(True)
    if bad == 'replaced_route':spt.template.action_head.bias = nn.Parameter(spt.template.action_head.bias.detach().clone())
    if bad == 'nonfinite':task.query['actions'].fill_(float('nan'))
    if bad == 'outer_cap':learner.completed_updates = 50
    before = digest(spt.state_dict())
    with pytest.raises((ValueError, PermissionError)):learner.step((task,), ARMS[1])
    assert not learner.optimizer.state and digest(spt.state_dict()) == before
