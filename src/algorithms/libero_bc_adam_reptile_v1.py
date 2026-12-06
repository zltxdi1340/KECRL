"""Context-free Adam-Reptile over the v3 Policy's trainable route."""
from __future__ import annotations

from itertools import combinations
import math

import torch

from src.algorithms.libero_bc_fomaml_v3 import bc_loss_v3
from src.algorithms.libero_bc_fomaml_inner_horizon_v1 import A, C
from src.skills.libero_pick_place_spt_v3 import validate_policy

R = 'R_adam_reptile_context_free'
W = 'W_warm_adam_reptile_context_free'
ARMS = (A, C, R, W)
K = 20
BETA = .25
ADAM = dict(lr=.0003, betas=(.9, .999), eps=1e-8, weight_decay=0.)


def _squared_norm(values):
    return sum(torch.dot(v.flatten(), v.flatten()) for v in values)


def adam_step(policy, route, optimizer, batch, *, learn, measure=False):
    """Use one existing BC forward/backward and the target's Adam/clipping."""
    optimizer.zero_grad(set_to_none=True)
    loss = learn(lambda: bc_loss_v3(policy, batch))
    loss.backward()
    parameters = [p for _, p in route]
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    if not measure:
        optimizer.step()
        return float(loss.detach())
    with torch.no_grad():
        before = tuple(p.detach().clone() for p in parameters)
    optimizer.step()
    with torch.no_grad():
        step_length = _squared_norm(tuple(p - old for p, old in zip(parameters, before))).sqrt()
    return loss.detach(), norm.detach(), step_length


def reptile_step(candidate, tasks, batches, *, learn, update, inner_step):
    """Run fresh Adam per task and commit one equal-task pull toward the endpoints.

    Callback wrappers observe and budget actual calls. The telemetry uses the
    existing minibatch losses and tensor differences, with no extra forward.
    """
    if len(tasks) != 4:
        raise ValueError('Adam-Reptile requires four ordered source tasks')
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
            observations.append(inner_step(lambda: adam_step(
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
            mean = tuple(sum(values) / 4 for values in zip(*endpoints))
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
                    for (i, j), dot in zip(combinations(range(4), 2), dots)]
    valid = [v for v in pair_cosines if v is not None]
    for task, row in zip(tasks, rows):
        row.update(task_id=task.parameter_binding['task_id'], clip_count=int(row['clip_count']))
        if not all(math.isfinite(v) for v in row.values()):
            raise ValueError('nonfinite inner telemetry')
    return dict(tasks=rows, pairwise_cosines=pair_cosines,
                mean_pairwise_cosine=sum(valid) / len(valid) if valid else None,
                mean_displacement=mean_length, outer_displacement=outer_length,
                resultant_ratio=mean_length / (sum(lengths) / 4) if any(lengths) else None)
