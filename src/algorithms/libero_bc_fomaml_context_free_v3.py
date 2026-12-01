"""First-order identity pullback; frozen backbone and policy loss unchanged."""
from __future__ import annotations

import torch

from src.algorithms.libero_bc_fomaml import LiberoBCFOMAMLConfig, clip_gradient_tuple
from src.algorithms.libero_bc_fomaml_v3 import bc_loss_v3, gradients, adapt500
from src.skills.libero_pick_place_spt_context_free_v3 import ARMS, SOURCE_TASKS
from src.skills.libero_pick_place_spt_v3 import validate_policy


class ContextFreeFirstOrderLearnerV3:
    def __init__(self, candidate, *, probe_task, config=LiberoBCFOMAMLConfig()):
        if candidate.arm not in ARMS[1:] or type(probe_task) is not int or probe_task not in [0, 1]:
            raise ValueError('B-prime/C-prime source learner and probe0/1 required')
        if (config.inner_lr, config.outer_lr, config.gradient_clip_norm) != (.001, .0003, 1.):
            raise ValueError('source50 rates/clipping are frozen')
        self.candidate, self.probe_task, self.config = candidate, probe_task, config
        self.route = candidate.generator_route()
        self.optimizer = torch.optim.Adam([p for _, p in self.route], lr=config.outer_lr,
            betas=(.9,.999), eps=1e-8, weight_decay=0.)
        self.completed_updates = 0

    def _check_route(self):
        current = self.candidate.generator_route()
        if tuple((n,id(p)) for n,p in current) != tuple((n,id(p)) for n,p in self.route):
            raise ValueError('constant generator optimizer route changed')

    def _validate_task(self, task):
        identity = self.candidate.validate_spi(task.spi)
        if identity not in SOURCE_TASKS or identity == self.probe_task:
            raise PermissionError('probe or sealed SPI cannot update shared initialization')

    def task_gradients(self, task, arm):
        if arm != self.candidate.arm: raise ValueError('objective/arm mismatch')
        self._validate_task(task); self._check_route()
        policy = self.candidate.instantiate(task.spi).policy; policy.train()
        route = validate_policy(policy)
        if tuple('template.'+n for n,_ in route) != tuple(n for n,_ in self.route):
            raise ValueError('policy/shared-initialization route order differs')
        support_loss = bc_loss_v3(policy, task.support)
        support_gradient = gradients(support_loss, route)
        if arm == ARMS[1]:
            update,_ = clip_gradient_tuple(support_gradient, self.config.gradient_clip_norm)
            with torch.no_grad():
                for (_, parameter), gradient in zip(route, update):
                    parameter.add_(gradient, alpha=-self.config.inner_lr)
        query_loss = bc_loss_v3(policy, task.query)
        query_gradient = gradients(query_loss, route)
        # No generator VJP, extra parameters, context columns, or second order.
        output = query_gradient if arm == ARMS[1] else tuple((s+q)/2 for s,q in zip(support_gradient,query_gradient))
        validate_policy(policy)
        return output, dict(support_loss=float(support_loss.detach()), query_loss=float(query_loss.detach()),
            data_gradient_calls=2, generator_vjp_calls=0, identity_pullbacks=1,
            disposable_policy_sgd_updates=int(arm==ARMS[1]))

    def step(self, tasks, arm):
        self._check_route()
        if self.completed_updates >= 50: raise ValueError('source outer50 exhausted')
        if len(tasks) != 4 or arm != self.candidate.arm:
            raise ValueError('exact four source tasks and matching objective required')
        for task in tasks: self._validate_task(task)
        identities = [task.spi.parameter_binding['task_id'] for task in tasks]
        if identities != sorted(t for t in SOURCE_TASKS if t != self.probe_task):
            raise ValueError('source4 identities/order differ')
        values = [self.task_gradients(task,arm) for task in tasks]
        mean = tuple(sum(value[0][i] for value in values)/4 for i in range(len(self.route)))
        mean,norm = clip_gradient_tuple(mean,self.config.gradient_clip_norm)
        self.optimizer.zero_grad(set_to_none=True)
        for (_,parameter),gradient in zip(self.route,mean): parameter.grad = gradient
        self.optimizer.step(); self.completed_updates += 1
        self._check_route()
        return dict(arm=arm,source_spi_count=4,outer_gradient_norm=norm,generator_optimizer_updates=1,
            data_gradient_calls=8,generator_vjp_calls=0,identity_pullbacks=4,
            disposable_policy_sgd_updates=4*int(arm==ARMS[1]))
