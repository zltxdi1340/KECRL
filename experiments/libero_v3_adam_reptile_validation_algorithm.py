"""Validation-only five-task aggregation with the audited Adam and loss."""
from itertools import combinations
import math

import torch

from experiments.libero_v3_adam_reptile_validation_protocol import SOURCES
from src.algorithms import libero_bc_adam_reptile_v1 as audited
from src.algorithms.libero_bc_fomaml import LiberoBCFOMAMLConfig
from src.algorithms.libero_bc_fomaml_inner_horizon_v1 import InnerHorizonLearner
from src.algorithms.libero_bc_fomaml_context_free_outer200 import clip_with_telemetry
from src.skills.libero_pick_place_spt_v3 import validate_policy

ADAM, BETA, K = audited.ADAM, audited.BETA, audited.K
_squared_norm = audited._squared_norm


class FiveTaskBC(InnerHorizonLearner):
    """Reuse the audited per-task BC gradient and use an equal five-task mean."""
    def __init__(self, candidate):
        super().__init__(candidate, arm=audited.C, probe_task=0)
        self.config = LiberoBCFOMAMLConfig()

    def _validate_task(self, task):
        if self.candidate.validate_spi(task.spi) not in SOURCES:
            raise PermissionError('only source tasks can update pooled BC')

    def step(self, tasks, arm):
        self._check_horizon(arm)
        if tuple(t.spi.parameter_binding['task_id'] for t in tasks) != SOURCES or self.completed_updates>=200:
            raise ValueError('five-task pooled BC budget')
        values = [self.task_gradients(task,arm) for task in tasks]
        mean = tuple(sum(value[0][i] for value in values)/len(tasks) for i in range(len(self.route)))
        mean, norm, scale = clip_with_telemetry(mean,1.)
        self.optimizer.zero_grad(set_to_none=True)
        for (_,parameter),gradient in zip(self.route,mean):
            parameter.grad = gradient
        self.optimizer.step()
        self.completed_updates+=1
        return dict(data_gradient_calls=10,telemetry=dict(tasks=[v[1]['telemetry'] for v in values],
                    preclip_mean_gradient_norm=norm,outer_clipped=scale<1.))


def reptile_step(candidate, tasks, batches, *, learn, update, inner_step):
    """Run fresh Adam per task and commit one equal-task pull toward the endpoints.

    Callback wrappers observe and budget actual calls. The telemetry uses the
    existing minibatch losses and tensor differences, with no extra forward.
    """
    if tuple(task.parameter_binding['task_id'] for task in tasks) != SOURCES:
        raise ValueError('exact five ordered source tasks required')
    n_tasks = len(tasks)
    shared = candidate.generator_route()
    start = tuple(p.detach().clone() for _, p in shared)
    endpoints, stats = [], []
    for task in tasks:
        policy = candidate.instantiate(task).policy
        policy.train()
        route = validate_policy(policy)
        if tuple('template.' + n for n, _ in route) != tuple(n for n, _ in shared):
            raise ValueError('Adam-Reptile route mismatch')
        optimizer = torch.optim.Adam([p for _, p in route], **ADAM)
        observations = []
        for k in range(K):
            batch = batches(task, k)
            observations.append(inner_step(lambda: audited.adam_step(
                policy, route, optimizer, batch, learn=learn, measure=True)))
        with torch.no_grad():
            delta = tuple(p.detach() - old for (_, p), old in zip(route, start))
            losses, norms, lengths = (torch.stack(values) for values in zip(*observations))
            stats.append(torch.stack((_squared_norm(delta).sqrt(), lengths.sum(),
                                      losses[0], losses[-1],
                                      (1. / (norms + 1e-6) < 1.).sum().to(losses.dtype))))
        endpoints.append(delta)

    def pull():
        with torch.no_grad():
            mean = tuple(sum(values) / n_tasks for values in zip(*endpoints))
            for (_, parameter), delta in zip(shared, mean):
                parameter.add_(delta, alpha=BETA)
            actual = tuple(p.detach() - old for (_, p), old in zip(shared, start))
            dots = [sum(torch.dot(a.flatten(), b.flatten()) for a, b in zip(x, y))
                    for x, y in combinations(endpoints, 2)]
            scalars = torch.stack([*dots, _squared_norm(mean).sqrt(),
                                   _squared_norm(actual).sqrt()]).cpu().tolist()
        return scalars

    *dots, mean_length, outer_length = update(pull)
    names = ('net_displacement', 'cumulative_path_length', 'first_batch_loss',
             'last_batch_loss', 'clip_count')
    rows = [dict(zip(names, row)) for row in torch.stack(stats).cpu().tolist()]
    lengths = [row['net_displacement'] for row in rows]
    pair_cosines = [max(-1., min(1., dot / (lengths[i] * lengths[j])))
                    if lengths[i] and lengths[j] else None
                    for (i, j), dot in zip(combinations(range(n_tasks), 2), dots)]
    valid = [v for v in pair_cosines if v is not None]
    for task, row in zip(tasks, rows):
        row.update(task_id=task.parameter_binding['task_id'], clip_count=int(row['clip_count']))
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError('nonfinite inner telemetry')
    return dict(tasks=rows, pairwise_cosines=pair_cosines,
                mean_pairwise_cosine=sum(valid) / len(valid) if valid else None,
                mean_displacement=mean_length, outer_displacement=outer_length,
                resultant_ratio=mean_length / (sum(lengths) / n_tasks) if any(lengths) else None)
