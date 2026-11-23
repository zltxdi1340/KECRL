"""Strict trainable-only first-order source updates and fixed500 target fitting."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from src.algorithms.libero_bc_fomaml import LiberoBCFOMAMLConfig, LiberoBCMetaTask, clip_gradient_tuple
from src.algorithms.libero_bc_policy import masked_behavior_cloning_loss
from src.skills.libero_pick_place_spt_v3 import trainable_named, validate_policy, SOURCE_TASKS


def bc_loss_v3(policy, batch):
    core = {'joint_states', 'gripper_states', 'actions', 'valid_mask'}
    pixels = {'agentview_rgb', 'eye_in_hand_rgb'}
    features = {'agentview_features', 'eye_in_hand_features'}
    metadata = {'demonstration_index', 'start_index', 'task_id'}
    keys = set(batch)
    mode = pixels if pixels <= keys and not features & keys else features if features <= keys and not pixels & keys else None
    if mode is None or not core <= keys or keys - core - mode - metadata:
        raise ValueError('exact public pixel or detached feature batch required')
    mask = batch['valid_mask']
    if mask.dtype != torch.bool or not bool(mask.any()):
        raise ValueError('nonempty boolean valid mask required')
    if not torch.isfinite(batch['actions']).all():
        raise ValueError('finite action labels required')
    if mode == pixels:
        fn = policy.forward_sequence
        names = ('agentview_rgb', 'eye_in_hand_rgb', 'joint_states', 'gripper_states')
    else:
        fn = policy.forward_feature_sequence
        names = ('agentview_features', 'eye_in_hand_features', 'joint_states', 'gripper_states')
    prediction, _ = fn(*(batch[k] for k in names))
    loss = masked_behavior_cloning_loss(prediction, batch['actions'], mask)
    if not torch.isfinite(loss):
        raise ValueError('nonfinite BC loss')
    return loss


def gradients(loss, route):
    if not route or any(not p.requires_grad for _, p in route):
        raise ValueError('autograd route includes frozen parameters')
    result = torch.autograd.grad(loss, tuple(p for _, p in route), create_graph=False, allow_unused=False)
    if any(not torch.isfinite(g).all() for g in result):
        raise ValueError('nonfinite source gradient')
    return tuple(g.detach() for g in result)


class LiberoBCFirstOrderLearnerV3:
    def __init__(self, candidate, *, probe_task, config=LiberoBCFOMAMLConfig()):
        if candidate.arm not in ['B_fomaml', 'C_pooled_bc'] or probe_task not in [0, 1] or type(probe_task) is not int:
            raise ValueError('source B/C candidate and probe0/1 required; A cannot receive source updates')
        self.candidate, self.probe_task, self.config = candidate, probe_task, config
        self.route = candidate.generator_route()
        self.optimizer = torch.optim.Adam([p for _, p in self.route], lr=config.outer_lr,
            betas=(.9, .999), eps=1e-8, weight_decay=0.)
        self.completed_updates = 0

    def _check_route(self):
        current = self.candidate.generator_route()
        if tuple((n, id(p)) for n, p in current) != tuple((n, id(p)) for n, p in self.route):
            raise ValueError('generator trainable route changed after optimizer construction')

    def _validate_task(self, task):
        self.candidate._context(task.spi)
        identity = task.spi.parameter_binding['task_id']
        if identity not in SOURCE_TASKS or identity == self.probe_task:
            raise PermissionError('probe or non-source task cannot update the source generator')

    def task_gradients(self, task: LiberoBCMetaTask, arm):
        if arm != self.candidate.arm:
            raise ValueError('source objective does not match candidate arm')
        self._validate_task(task)
        self._check_route()
        policy = self.candidate.instantiate(task.spi).policy
        policy.train()
        route = validate_policy(policy)
        support_loss = bc_loss_v3(policy, task.support)
        support_gradient = gradients(support_loss, route)
        if arm == 'B_fomaml':
            update, _ = clip_gradient_tuple(support_gradient, self.config.gradient_clip_norm)
            with torch.no_grad():
                for (_, parameter), gradient in zip(route, update):
                    parameter.add_(gradient, alpha=-self.config.inner_lr)
        query_loss = bc_loss_v3(policy, task.query)
        query_gradient = gradients(query_loss, route)
        output_gradient = query_gradient if arm == 'B_fomaml' else tuple((s + q) / 2 for s, q in zip(support_gradient, query_gradient))
        generated = dict(trainable_named(self.candidate.template))
        weight, bias = self.candidate.generated_action_head_parameters(task.spi)
        generated['action_head.weight'], generated['action_head.bias'] = weight, bias
        if tuple(generated) != tuple(n for n, _ in route):
            raise ValueError('generated/adapted trainable names or order differ')
        omega = self.candidate.generator_route()
        pullback = torch.autograd.grad(tuple(generated.values()), tuple(p for _, p in omega),
            grad_outputs=output_gradient, create_graph=False, allow_unused=False)
        if any(not torch.isfinite(g).all() for g in pullback):
            raise ValueError('nonfinite first-order generator pullback')
        validate_policy(policy)
        return tuple(g.detach() for g in pullback), dict(support_loss=float(support_loss.detach()),
            query_loss=float(query_loss.detach()), data_gradient_calls=2, generator_vjp_calls=1,
            disposable_policy_sgd_updates=int(arm == 'B_fomaml'))

    def step(self, tasks, arm):
        self._check_route()
        if self.completed_updates >= 50:
            raise ValueError('source outer50 budget exhausted')
        if not tasks or len(tasks) > 4 or arm != self.candidate.arm:
            raise ValueError('one to four source SPI gradients for the matching objective required')
        for task in tasks:
            self._validate_task(task)
        ids = [task.spi.parameter_binding['task_id'] for task in tasks]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate source SPI in meta batch')
        values = [self.task_gradients(task, arm) for task in tasks]
        mean = tuple(sum(v[0][i] for v in values) / len(values) for i in range(len(self.route)))
        mean, norm = clip_gradient_tuple(mean, self.config.gradient_clip_norm)
        self.candidate.generator_route()
        self.optimizer.zero_grad(set_to_none=True)
        for (_, parameter), gradient in zip(self.route, mean):
            parameter.grad = gradient
        self.optimizer.step()
        self.completed_updates += 1
        self.candidate.generator_route()
        return dict(arm=arm, source_spi_count=len(tasks), outer_gradient_norm=norm,
            generator_optimizer_updates=1, data_gradient_calls=2 * len(tasks), generator_vjp_calls=len(tasks),
            disposable_policy_sgd_updates=len(tasks) if arm == 'B_fomaml' else 0)


@dataclass
class Adaptation500:
    policy: object
    optimizer: object
    losses: tuple[float, ...]
    updates: int


def adapt500(generator, spi, batch_for_update):
    """Exactly500 support updates, no IO; the future runner owns data admission."""
    policy = generator.instantiate(spi).policy
    policy.train()
    route = validate_policy(policy)
    optimizer = torch.optim.Adam([p for _, p in route], lr=3e-4, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    losses = []
    for step in range(500):
        optimizer.zero_grad(set_to_none=True)
        loss = bc_loss_v3(policy, batch_for_update(step))
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_([p for _, p in route], 1.)
        if not torch.isfinite(norm):
            raise ValueError('nonfinite target gradient')
        optimizer.step()
        losses.append(float(loss.detach()))
        validate_policy(policy)
    return Adaptation500(policy, optimizer, tuple(losses), 500)
