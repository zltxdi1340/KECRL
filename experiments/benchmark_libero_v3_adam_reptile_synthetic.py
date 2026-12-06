"""Blank v3 GPU0 timing for the actual Adam-Reptile and warm-prefix routes."""
from __future__ import annotations

from time import perf_counter

import torch

from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_freeze as freeze
from experiments import libero_v3_adam_reptile_protocol as p
from experiments.libero_v3_inner_horizon_synthetic import zero_payload_guard
from experiments.run_libero_v3_adam_reptile import real_profile, prefix_signature
from src.algorithms.libero_bc_adam_reptile_v1 import ADAM, adam_step, reptile_step
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
from src.algorithms.libero_bc_fomaml_inner_horizon_v1 import InnerHorizonLearner


def benchmark():
    cfg = p.make_science()
    device, gpu = e.previous.runtime(cfg)
    with zero_payload_guard():
        profile = real_profile(cfg)
        cohort = profile['factory'](p.SEEDS[0], None)
        candidate = cohort[p.R].to(device)
        spi = [profile['spis'][t] for t in p.SOURCES if t != 0]
        features = torch.randn(32, 10, 512, 4, 4, device=device)
        cache = dict(agentview_features=features, eye_in_hand_features=features.clone(),
                     joint_states=torch.zeros(32, 10, 7, device=device),
                     gripper_states=torch.zeros(32, 10, 2, device=device),
                     actions=torch.zeros(32, 10, 7, device=device),
                     valid_mask=torch.ones(32, 10, device=device, dtype=torch.bool))
        from experiments.run_libero_v3_source_abc import batch

        def data(spi, index):
            return batch(cache, [(index + i + spi.parameter_binding['task_id']) % 32 for i in range(8)], device)

        def direct(fn):
            return fn()

        def reptile():
            return reptile_step(candidate, spi, data, learn=direct, update=direct, inner_step=direct)

        control = cohort[p.C].to(device)
        learner = InnerHorizonLearner(control, arm=p.C, probe_task=0)
        tasks = [LiberoBCMetaTask(t, data(t, 0), data(t, 1)) for t in spi]

        def bc():
            learner.step(tasks, p.C)

        policy = control.instantiate(spi[0]).policy
        route = profile['validate'](policy)
        optimizer = torch.optim.Adam([v for _, v in route], **ADAM)

        def target():
            adam_step(policy, route, optimizer, data(spi[0], 0), learn=direct)

        def sample(fn, n):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            start = perf_counter()
            for _ in range(n):
                fn()
            torch.cuda.synchronize()
            return (perf_counter() - start) / n

        r, c, t = sample(reptile, 16), sample(bc, 16), sample(target, 40)
        prefix = sample(lambda: prefix_signature(control, learner.optimizer), 12)
    projected = 1560*r + 2040*c + 12000*t + 1680*prefix
    # Allow cache construction, durable I/O and control overhead from separate
    # phases that the blank tensor benchmark does not time.
    value = dict(GPU=gpu, zero_research_payload=True, native_steps=0,
                 seconds_per_reptile_outer=r, seconds_per_pooled_bc_outer=c,
                 seconds_per_target_adam=t, seconds_per_prefix_signature=prefix,
                 predicted_loop_seconds=projected, wall_headroom_seconds=900,
                 projected_train_seconds=projected+900)
    e.previous.durable_json(freeze.VALIDATION/'blank-gpu0.json', value)
    return value


if __name__ == '__main__':
    import json
    print(json.dumps(benchmark()), flush=True)
