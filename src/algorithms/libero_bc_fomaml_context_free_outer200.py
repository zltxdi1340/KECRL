"""Opt-in source200 ablation; no loaders, execution authority or changed defaults.

The first50 optimizer updates are identical to source50 for identical batches.
Telemetry consumes existing detached gradients, never another loss evaluation.
"""
from __future__ import annotations

import math
import torch

from src.algorithms.libero_bc_fomaml_context_free_v3 import ContextFreeFirstOrderLearnerV3
from src.algorithms.libero_bc_fomaml_v3 import bc_loss_v3, gradients, adapt500
from src.skills.libero_pick_place_spt_context_free_v3 import ARMS, SOURCE_TASKS
from src.skills.libero_pick_place_spt_v3 import validate_policy

OUTER_UPDATES = 200


def gradient_norm(values):
    """Same reduction and dtype as the historical clipping implementation."""
    result = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in values]))
    if not torch.isfinite(result):
        raise ValueError('nonfinite BC gradient norm')
    return result


def clip_with_telemetry(values, limit):
    # Preserve the original float operations, including its epsilon. Logging
    # scale<1 also handles norm==limit correctly; norm>limit alone does not.
    norm = gradient_norm(values)
    scale = torch.clamp(limit / (norm + 1e-6), max=1.0)
    return tuple(g * scale for g in values), float(norm), float(scale)


class ContextFreeOuter200Learner(ContextFreeFirstOrderLearnerV3):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.telemetry_extra_norm_reductions = 0
        self.clipping_counts = dict(support_events=0, support_clipped=0, outer_events=0, outer_clipped=0)

    def _extra_norm(self, values):
        self.telemetry_extra_norm_reductions += 1
        with torch.no_grad():
            return float(gradient_norm(values))

    def task_gradients(self, task, arm):
        if arm != self.candidate.arm:
            raise ValueError('objective/arm mismatch')
        self._validate_task(task)
        self._check_route()
        policy = self.candidate.instantiate(task.spi).policy
        policy.train()
        route = validate_policy(policy)
        if tuple('template.' + n for n, _ in route) != tuple(n for n, _ in self.route):
            raise ValueError('policy/shared-initialization route order differs')
        support_loss = bc_loss_v3(policy, task.support)
        support_gradient = gradients(support_loss, route)
        support_scale = None
        if arm == ARMS[1]:
            update, support_norm, support_scale = clip_with_telemetry(support_gradient, self.config.gradient_clip_norm)
            with torch.no_grad():
                for (_, parameter), gradient in zip(route, update):
                    parameter.add_(gradient, alpha=-self.config.inner_lr)
        else:
            support_norm = self._extra_norm(support_gradient)
        query_loss = bc_loss_v3(policy, task.query)
        query_gradient = gradients(query_loss, route)
        query_norm = self._extra_norm(query_gradient)
        output = query_gradient if arm == ARMS[1] else tuple((s + q) / 2 for s, q in zip(support_gradient, query_gradient))
        task_norm = query_norm if arm == ARMS[1] else self._extra_norm(output)
        validate_policy(policy)
        return output, dict(support_loss=float(support_loss.detach()), query_loss=float(query_loss.detach()),
            data_gradient_calls=2, generator_vjp_calls=0, identity_pullbacks=1,
            disposable_policy_sgd_updates=int(arm == ARMS[1]),
            telemetry=dict(task_id=task.spi.parameter_binding['task_id'],
                support_loss=float(support_loss.detach()), query_loss=float(query_loss.detach()),
                support_gradient_norm=support_norm, query_gradient_norm=query_norm, task_gradient_norm=task_norm,
                support_clip_applied=arm == ARMS[1], support_clip_scale=support_scale,
                support_clip_triggered=support_scale is not None and support_scale < 1.))

    def step(self, tasks, arm):
        self._check_route()
        if self.completed_updates >= OUTER_UPDATES:
            raise ValueError('source outer200 exhausted')
        if len(tasks) != 4 or arm != self.candidate.arm:
            raise ValueError('exact four source tasks and matching objective required')
        for task in tasks:
            self._validate_task(task)
        if [t.spi.parameter_binding['task_id'] for t in tasks] != sorted(t for t in SOURCE_TASKS if t != self.probe_task):
            raise ValueError('source4 identities/order differ')
        norm_before = self.telemetry_extra_norm_reductions
        values = [self.task_gradients(task, arm) for task in tasks]
        mean = tuple(sum(value[0][i] for value in values) / 4 for i in range(len(self.route)))
        mean, norm, scale = clip_with_telemetry(mean, self.config.gradient_clip_norm)
        self.optimizer.zero_grad(set_to_none=True)
        for (_, parameter), gradient in zip(self.route, mean):
            parameter.grad = gradient
        self.optimizer.step()
        self.completed_updates += 1
        self._check_route()
        stats = [value[1]['telemetry'] for value in values]
        self.clipping_counts['support_events'] += sum(row['support_clip_applied'] for row in stats)
        self.clipping_counts['support_clipped'] += sum(row['support_clip_triggered'] for row in stats)
        self.clipping_counts['outer_events'] += 1
        self.clipping_counts['outer_clipped'] += int(scale < 1.)
        counts = dict(self.clipping_counts)
        # RMS dispersion of the four sampled task gradient vectors, before
        # outer clipping. This is not variance across seeds or a convergence test.
        dispersion = math.sqrt(max(0., sum(row['task_gradient_norm'] ** 2 for row in stats) / 4 - norm ** 2))
        return dict(arm=arm, source_spi_count=4, outer_gradient_norm=norm, generator_optimizer_updates=1,
            data_gradient_calls=8, generator_vjp_calls=0, identity_pullbacks=4,
            disposable_policy_sgd_updates=4 * int(arm == ARMS[1]),
            telemetry=dict(tasks=stats, preclip_mean_gradient_norm=norm, outer_clip_scale=scale,
                outer_clip_triggered=scale < 1., task_gradient_rms_dispersion=dispersion,
                extra_gradient_norm_reductions=self.telemetry_extra_norm_reductions - norm_before,
                cumulative_clipping=counts,
                support_clipping_frequency=counts['support_clipped'] / counts['support_events'] if counts['support_events'] else None,
                outer_clipping_frequency=counts['outer_clipped'] / counts['outer_events']))
