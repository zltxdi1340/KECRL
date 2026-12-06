"""Opt-in K1/K5 identity-pullback FOMAML on the unchanged v3 Policy.

Each task supplies one support minibatch, reused at all K inner iterates.
Only the terminal query gradient is pulled back; no inner Hessian or VJP.
No payload loading, active-SPT acceptance, or research execution authority.
"""
from __future__ import annotations

import math

import torch

from src.algorithms.libero_bc_fomaml import LiberoBCFOMAMLConfig
from src.algorithms.libero_bc_fomaml_v3 import bc_loss_v3, gradients, adapt500
from src.algorithms.libero_bc_fomaml_context_free_outer200 import (
    ContextFreeOuter200Learner, clip_with_telemetry,
)
from src.skills.libero_pick_place_spt_context_free_v3 import (
    ARMS as LEGACY_ARMS, SOURCE_TASKS, make_context_free_abc,
)
from src.skills.libero_pick_place_spt_v3 import validate_policy

ARMS = (
    'A_original', 'B1_fomaml_context_free', 'B5_fomaml_context_free',
    'C_pooled_bc_context_free',
)
A, B1, B5, C = ARMS
BASE_ARMS = {A: LEGACY_ARMS[0], B1: LEGACY_ARMS[1],
             B5: LEGACY_ARMS[1], C: LEGACY_ARMS[2]}
INNER_STEPS = {A: 0, B1: 1, B5: 5, C: 0}
OUTER_UPDATES = 200


def make_horizon_cohort(record, policy_config, *, seed, public_state=None):
    """Four independent, byte-paired Policies; B1/B5 share the legacy B type."""
    original = make_context_free_abc(record, policy_config, seed=seed, public_state=public_state)
    return {
        A: original[LEGACY_ARMS[0]], B1: original[LEGACY_ARMS[1]],
        B5: original[LEGACY_ARMS[1]].clone_candidate(),
        C: original[LEGACY_ARMS[2]],
    }


class InnerHorizonLearner(ContextFreeOuter200Learner):
    def __init__(self, candidate, *, arm, probe_task, config=LiberoBCFOMAMLConfig()):
        if type(arm) is not str or arm not in ARMS[1:] or candidate.arm != BASE_ARMS[arm]:
            raise ValueError('matching learned horizon arm and legacy constant generator required')
        super().__init__(candidate, probe_task=probe_task, config=config)
        self.arm, self.inner_steps = arm, INNER_STEPS[arm]

    def _check_horizon(self, arm):
        if (arm != self.arm or type(self.inner_steps) is not int
                or self.inner_steps != INNER_STEPS[self.arm]
                or self.candidate.arm != BASE_ARMS[self.arm]):
            raise ValueError('horizon, objective, or constant-generator route changed')
        self._check_route()

    def task_gradients(self, task, arm):
        self._check_horizon(arm)
        self._validate_task(task)
        policy = self.candidate.instantiate(task.spi).policy
        policy.train()
        route = validate_policy(policy)
        if tuple('template.' + n for n, _ in route) != tuple(n for n, _ in self.route):
            raise ValueError('policy/shared-initialization route order differs')
        inner = []
        support_gradient = None
        for index in range(max(1, self.inner_steps)):
            # Re-evaluate the SAME support tensor at the current iterate.
            support_loss = bc_loss_v3(policy, task.support)
            support_gradient = gradients(support_loss, route)
            scale = None
            if self.inner_steps:
                update, norm, scale = clip_with_telemetry(
                    support_gradient, self.config.gradient_clip_norm)
                with torch.no_grad():
                    for (_, parameter), gradient in zip(route, update):
                        parameter.add_(gradient, alpha=-self.config.inner_lr)
            else:
                norm = self._extra_norm(support_gradient)
            validate_policy(policy)
            inner.append(dict(index=index, support_loss=float(support_loss.detach()),
                              support_gradient_norm=norm, clip_scale=scale,
                              clipped=scale is not None and scale < 1.))
        query_loss = bc_loss_v3(policy, task.query)
        query_gradient = gradients(query_loss, route)
        query_norm = self._extra_norm(query_gradient)
        output = (query_gradient if self.inner_steps
                  else tuple((s + q) / 2 for s, q in zip(support_gradient, query_gradient)))
        task_norm = query_norm if self.inner_steps else self._extra_norm(output)
        validate_policy(policy)
        first = inner[0]
        return output, dict(
            arm=arm, support_loss=first['support_loss'], query_loss=float(query_loss.detach()),
            data_gradient_calls=max(1, self.inner_steps) + 1,
            generator_vjp_calls=0, identity_pullbacks=1,
            disposable_policy_sgd_updates=self.inner_steps,
            telemetry=dict(
                task_id=task.spi.parameter_binding['task_id'],
                support_loss=first['support_loss'], query_loss=float(query_loss.detach()),
                support_gradient_norm=first['support_gradient_norm'],
                query_gradient_norm=query_norm, task_gradient_norm=task_norm,
                support_clip_applied=bool(self.inner_steps),
                support_clip_scale=first['clip_scale'],
                support_clip_triggered=any(row['clipped'] for row in inner),
                support_clip_events=self.inner_steps,
                support_clipped_events=sum(row['clipped'] for row in inner),
                inner=inner, support_minibatch_reused=True,
                support_loss_positions='before each inner update; no extra post-K support forward',
                query_position='after all inner updates' if self.inner_steps else 'unadapted'))

    def step(self, tasks, arm):
        self._check_horizon(arm)
        if self.completed_updates >= OUTER_UPDATES:
            raise ValueError('source outer200 exhausted')
        if len(tasks) != 4:
            raise ValueError('exact four source tasks required')
        for task in tasks:
            self._validate_task(task)
        if [task.spi.parameter_binding['task_id'] for task in tasks] != sorted(
                t for t in SOURCE_TASKS if t != self.probe_task):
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
        self._check_horizon(arm)
        stats = [value[1]['telemetry'] for value in values]
        self.clipping_counts['support_events'] += sum(row['support_clip_events'] for row in stats)
        self.clipping_counts['support_clipped'] += sum(row['support_clipped_events'] for row in stats)
        self.clipping_counts['outer_events'] += 1
        self.clipping_counts['outer_clipped'] += int(scale < 1.)
        counts = dict(self.clipping_counts)
        dispersion = math.sqrt(max(
            0., sum(row['task_gradient_norm'] ** 2 for row in stats) / 4 - norm ** 2))
        return dict(
            arm=arm, source_spi_count=4, outer_gradient_norm=norm,
            generator_optimizer_updates=1,
            data_gradient_calls=4 * (max(1, self.inner_steps) + 1),
            generator_vjp_calls=0, identity_pullbacks=4,
            disposable_policy_sgd_updates=4 * self.inner_steps,
            telemetry=dict(
                tasks=stats, preclip_mean_gradient_norm=norm, outer_clip_scale=scale,
                outer_clip_triggered=scale < 1., task_gradient_rms_dispersion=dispersion,
                extra_gradient_norm_reductions=self.telemetry_extra_norm_reductions - norm_before,
                cumulative_clipping=counts,
                support_clipping_frequency=(
                    counts['support_clipped'] / counts['support_events']
                    if counts['support_events'] else None),
                outer_clipping_frequency=counts['outer_clipped'] / counts['outer_events']))
