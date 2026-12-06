"""Final source-development Adam-Reptile design, with no payload authority."""
from __future__ import annotations

from copy import deepcopy
import json

import torch

from experiments import libero_v3_inner_horizon_protocol as parent
from experiments.libero_v3_inner_horizon_freeze import pin
from src.algorithms.libero_bc_adam_reptile_v1 import A, C, R, W, ARMS, ADAM, BETA, K

ROOT, require = parent.ROOT, parent.require
SEEDS = (2026120301, 2026120302, 2026120303)
PROBES, SOURCES = parent.PROBES, parent.SOURCES
SCIENCE = ROOT / 'configs/libero-v3-adam-reptile-science_v1.json'
RUN = 'libero-v3-adam-reptile-20261203-v1'
DEADLINE = '2026-12-08'
OUTER, PREFIX = 200, 140
POLICY_PARAMETERS = 1499144


def budget():
    bc = {A: 0, C: 1200, R: 0, W: 840}
    reptile = {A: 0, C: 0, R: 1200, W: 360}
    gradients = {arm: bc[arm] * 8 + reptile[arm] * 4 * K for arm in ARMS}
    return dict(source_outer=3600, source_bc_outer=sum(bc.values()),
                source_reptile_outer=sum(reptile.values()), source_temporary_adam=124800,
                source_data_gradients=sum(gradients.values()), source_gradient_by_arm=gradients,
                source_last200=18, target_updates=12000, target_last500=24,
                train_policy_forwards=sum(gradients.values()) + 12000, train_native_steps=0,
                train_probe_query_reads=0, train_initial_reads=0, generator_vjp=0,
                evaluation_episodes=480, evaluation_policy_steps_max=144000,
                evaluation_native_steps_max=146400)


def make_science():
    cfg = json.loads(parent.CONFIG.read_text())
    cfg.update(kind='libero_v3_source_adam_reptile', parent_definition=pin(parent.CONFIG),
               status='scientific_definition_no_payload_authority', arms=list(ARMS), seeds=list(SEEDS),
               source_learner='src.algorithms.libero_bc_adam_reptile_v1.reptile_step',
               policy_factory='experiments.run_libero_v3_adam_reptile.real_profile',
               arm_semantics={A: 'fixed', C: 'pooled_bc_200', R: 'adam_reptile_200',
                              W: 'same_pooled_bc_140_then_adam_reptile_60'},
               source_optimizer=dict(outer_updates=OUTER, warm_prefix=PREFIX, inner_steps=K,
                                     adam=deepcopy(ADAM), clip=1., beta=BETA, checkpoint='last200_only'),
               budgets=budget(), output=str(ROOT/'results'/RUN),
               checkpoints=str(ROOT/'checkpoints'/RUN), final_source_exploration=True,
               hard_deadline_local=DEADLINE, automatic_seed_extension=False,
               interpretation='fixed target budget; unequal source compute; warm switch package vs identical BC prefix')
    cfg['runtime'].update(training_and_cache_wall_seconds_max=7200,
                          closed_loop_wall_seconds_max=4800)
    cfg['sampling'].update(source_batches_shared=[C, W], target_batches_shared=list(ARMS),
        reptile_rule='CPU generator seed+probe*100000+2000003, sorted task order, one call for each [20,8] block, up to 200 updates; W switches at index 140 and shares corresponding R draws',
        union_order='meta_support then meta_query')
    continuation = cfg['continuation']
    for stale in ('candidate', 'horizon_comparison', 'horizon_comparison_controls_gate'):
        continuation.pop(stale, None)
    continuation.update(candidates=[R, W], any_candidate_passing=True)
    # Encode JSON types identically to the saved definition.
    return json.loads(json.dumps(cfg, allow_nan=False))


def is_bc(arm, index):
    return arm == C or (arm == W and index < PREFIX)


def schedule(seed, probe, sizes, *, source, reptile=False):
    require(seed in SEEDS and type(seed) is int and probe in PROBES and type(probe) is int,
            'unbound schedule identity')
    tasks = [task for task in SOURCES if task != probe]
    keys = [f'{t}:{r}' for t in tasks for r in ('meta_support', 'meta_query')] if source else ['support']
    require(set(keys) == set(sizes) and all(type(x) is int and 1 <= x <= 1024 for x in sizes.values()),
            'unexpected window size roster')
    if reptile:
        require(source, 'Reptile sampling is source-only')
        rng = torch.Generator().manual_seed(seed + probe * 100000 + 2000003)
        return [{str(t): torch.randint(sizes[f'{t}:meta_support'] + sizes[f'{t}:meta_query'],
                                       (K, 8), generator=rng).tolist()
                 for t in tasks} for _ in range(OUTER)]
    rng = torch.Generator().manual_seed(seed + probe * (100000 if source else 10000)
                                         + (1000003 if source else 777))
    return [{key: torch.randint(sizes[key], (8,), generator=rng).tolist() for key in keys}
            for _ in range(OUTER if source else 500)]


def jobs():
    return [dict(probe_task=t, seed=s, arm=a, initial_state_index=i,
                 episode_id=f'{t}-{s}-{a}-{i:02d}')
            for t in PROBES for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    plan = jobs()
    require(len(rows) == len(plan) and all(set(row) == set(job) | {'success'}
            and all(type(row[k]) is type(v) and row[k] == v for k, v in job.items())
            and type(row['success']) is bool for row, job in zip(rows, plan)),
            'decision requires exact complete ordered 480 outcomes')
    cells = {(x['probe_task'], x['seed'], x['initial_state_index'], x['arm']): x['success'] for x in rows}
    successes = {arm: sum(row['success'] for row in rows if row['arm'] == arm) for arm in ARMS}

    def compare(candidate, control):
        pairs = {(p, s, i): (cells[p, s, i, candidate], cells[p, s, i, control])
                 for p in PROBES for s in SEEDS for i in range(20)}
        per_seed = {str(s): sum(a-b for (_, ss, _), (a, b) in pairs.items() if s == ss) for s in SEEDS}
        per_probe = {str(p): sum(a-b for (pp, _, _), (a, b) in pairs.items() if p == pp) for p in PROBES}
        net = successes[candidate] - successes[control]
        return dict(net=net, per_seed=per_seed, per_probe=per_probe,
                    wins=sum(a and not b for a, b in pairs.values()),
                    losses=sum(b and not a for a, b in pairs.values()),
                    passed=net >= 6 and min(per_seed.values()) >= 0
                    and sum(x > 0 for x in per_seed.values()) >= 2 and min(per_probe.values()) >= -3)

    comparisons = {candidate: {control: compare(candidate, control) for control in (A, C)}
                   for candidate in (R, W)}
    passing = [candidate for candidate, cells in comparisons.items() if all(x['passed'] for x in cells.values())]
    return dict(passed=bool(passing), passing_candidates=passing, successes=successes,
                comparisons=comparisons, denominator_per_arm=120, validation_authorized=False,
                heldout_authorized=False, qualification_authorized=False)
