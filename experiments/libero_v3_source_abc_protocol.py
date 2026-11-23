"""Metadata-only source ABC science; no loader, training or environment authority."""
from __future__ import annotations

import json
from pathlib import Path

from experiments import libero_random_shift_prefix_execution_v7r2 as parent

ROOT, require, pin, write_new = parent.ROOT, parent.require, parent.pin, parent.write_new
CONFIG = ROOT / 'configs/libero-v3-source-abc-science_v1.json'
FREEZE = ROOT / 'configs/libero-v3-source-abc-scientific-freeze_v1.json'
STATIC = ROOT / 'configs/libero-pickplace-static-template_v3.json'
ARMS = ['A_original', 'B_fomaml', 'C_pooled_bc']
SEEDS = [2026112301, 2026112302, 2026112303]
SOURCES = [0, 1, 3, 4, 7]
CODE = ['src/skills/libero_pick_place_spt_v3.py', 'src/algorithms/libero_bc_fomaml_v3.py',
    'experiments/libero_v3_source_abc_protocol.py']
INPUTS = ['configs/libero-pickplace-static-template_v3.json',
    'configs/libero_spatial_skill_family_candidate_v1.json', 'configs/libero_spatial_bc_policy_candidate_v1.json',
    'configs/libero_spatial_transfer_split_candidate_v1.json', 'configs/libero_spatial_dataset_manifest_v1.json',
    'PROJECT_BIBLE.md', 'docs/libero-v3-static-template-and-skill-evolution-plan-2026-11-20.md']
HDF5_FIELDS = ['obs/agentview_rgb', 'obs/eye_in_hand_rgb', 'obs/joint_states', 'obs/gripper_states', 'actions']


def is_code_or_definition_path(path):
    """Classify declared paths without opening historical results or datasets."""
    path = Path(path)
    try:
        relative = path.relative_to(ROOT)
    except ValueError:
        return str(path).startswith('/home/zl202621/.conda/envs/libero-kecrl/') and path.suffix in ['.py', '.pyi', '.so', '.json', '.txt', '.toml']
    first = relative.parts[0]
    if first in ['AGENTS.md', 'PROJECT_BIBLE.md']:
        return True
    if first == 'scripts':
        return path.suffix in ['.py', '.sh']
    if first in ['src', 'experiments', 'tests', 'third_party']:
        return path.suffix in ['.py', '.pyi', '.so']
    if first == 'configs':
        return path.suffix in ['.json', '.yaml', '.yml', '.toml', '.txt']
    return first == 'docs' and path.suffix == '.md'


def scientific_code_inputs():
    # Read the binding as a declaration; do not call historical execution preflight.
    old = json.loads(parent.binding_path('handoff').read_text())
    require(old['status'] == 'bound_before_v7r2_prefix_payload', 'declared code lineage differs')
    selected, historical = [], []
    for item in old['code_dependencies']:
        (selected if is_code_or_definition_path(item['path']) else historical).append(item)
    return selected, historical


def budget():
    policy, omega = 1499144, 1518933
    groups, tasks, updates = 2 * 3, 4, 50
    source_gradients = groups * 2 * updates * tasks * 2
    pulls = groups * 2 * updates * tasks
    outer = groups * 2 * updates
    inner = groups * updates * tasks
    final_policies = groups * 3
    adaptation = final_policies * 500
    windows, roles, frames = 1024, 2 * 10, 10
    query = final_policies * (windows // 8)
    return dict(policy_trainable_parameters=policy, context_parameters=19789, generator_trainable_parameters=omega,
        source_generator_instances=18, source_outer_optimizer_updates=outer, disposable_source_sgd_updates=inner,
        source_data_gradient_calls=source_gradients, generator_vjp_calls=pulls,
        target_policies=final_policies, target_adaptation_updates=adaptation,
        target_query_forwards_max=query, training_forwards=source_gradients + adaptation,
        policy_forwards_training_and_query_max=source_gradients + adaptation + query,
        spatial_readout_calls_training_and_query_max=2 * (source_gradients + adaptation + query),
        source_gradient_coordinates=source_gradients * policy, source_inner_coordinate_writes=inner * policy,
        generator_gradient_coordinates=pulls * omega, generator_optimizer_coordinate_writes=outer * omega,
        target_adaptation_coordinate_writes=adaptation * policy,
        window_cache_constructions_max=roles, windows_per_role_max=windows, dataset_items_max=roles * windows,
        hdf5_slice_calls_max=roles * windows * 5, hdf5_opens_max=roles * 2,
        source_hdf5_sha_max=10, public_weight_sha_max=1, public_weight_load_max=1,
        frozen_encoder_calls_cache_max=roles * (windows // 8) * 2,
        frozen_encoder_image_rows_cache_max=roles * windows * frames * 2,
        feature_cache_payload_bytes_per_fold_max=10 * windows * frames * 2 * 512 * 4 * 4 * 4,
        target_last500_checkpoints=18, source_last50_checkpoints=12,
        closed_loop_episodes=360, adapters=18, resets=360, stabilization_steps=1800,
        closed_loop_policy_actions_max=108000, native_steps_max=109800,
        closed_loop_encoder_calls_max=216000, initial_banks=2, initial_rows_decoded=40,
        validation_episodes=0, heldout_episodes=0, qualification_episodes=0, extra_render_calls=0)


def make_science():
    static = json.loads(STATIC.read_text())
    base = json.loads((ROOT / 'configs/libero-task7-spatial-readout_v3.json').read_text())
    return dict(kind='libero_v3_source_internal_leave_one_ABC', version=1, formal_result=False,
        status='scientific_frozen_execution_not_bound', static_template=pin(STATIC),
        parent_execution_binding=pin(parent.binding_path('handoff')),
        parent_verification_scope='declared code/config/spec component closure only; historical numeric outputs/logs not reopened',
        inputs={name: pin(ROOT / name) for name in INPUTS},
        arms=list(ARMS), seeds=list(SEEDS), source_tasks=list(SOURCES),
        folds=[dict(probe=t, source_update_tasks=[s for s in SOURCES if s != t]) for t in [0, 1]],
        probe_interpretation='previously exposed source-internal SPI; no unseen-task claim',
        policy_factory='src.skills.libero_pick_place_spt_v3.make_v3_abc_generators',
        source_learner='src.algorithms.libero_bc_fomaml_v3.LiberoBCFirstOrderLearnerV3',
        target_adapter='src.algorithms.libero_bc_fomaml_v3.adapt500',
        policy=base['policy'], architecture=static['architecture'],
        context=dict(dimension=11, generator='shared_policy_plus_linear_context_action_head_residual',
            initializer='zero_context_residual', semantic_fields=['source_predicate', 'source_geometry', 'source_relation'],
            task_id_one_hot=False, exact_anchor_one_hot=False),
        source_optimizer=dict(outer_updates=50, inner_steps=1, inner_lr=.001, outer_lr=.0003,
            gradient_clip_norm=1., trainable_only=True, create_graph=False, allow_unused=False,
            A_source_updates=0, B_objective='adapted_query_first_order_pullback', C_objective='unadapted_mean_support_query_BC'),
        adaptation=static['learning_defaults'],
        sampling=dict(source_rng='seed+probe*100000+1000003_CPU_generator',
            target_rng='seed+probe*10000+777_CPU_generator', with_replacement=True,
            B_C_source_batches_shared=True, A_B_C_target_batches_shared=True, num_workers=0,
            source_order='ascending_task_id_support_then_query', all_target_fits_before_probe_query=True),
        fields=list(HDF5_FIELDS), support_demonstrations=list(range(30)), query_demonstrations=list(range(30, 50)),
        source_query_role='B/C training feedback, not independent source evaluation',
        probe_query_role='single last500 descriptive pass only after all9 fits of its fold; no update or selection',
        checkpoint_selection=False, source_endpoints='last50_only', target_endpoints='last500_only',
        public_weight_pin_declared_not_rehashed=static['public_weight_pin_declared_not_rehashed'],
        data_root=base['data_root'], versions=base['versions'], libero_revision=base['libero_revision'],
        runtime=dict(physical_gpu=0, dtype='float32', TF32=False, AMP=False, deterministic=True,
            torch_threads=1, interop_threads=1, feature_cache_limit_bytes=7 * 1024**3,
            RSS_limit_bytes=8 * 1024**3, CUDA_allocated_limit_bytes=8 * 1024**3,
            training_and_cache_wall_seconds_max=3600, closed_loop_wall_seconds_max=7200,
            CUDA_VISIBLE_DEVICES='0', MUJOCO_EGL_DEVICE_ID='0', MUJOCO_GL='egl',
            GPU_UUID=base.get('runtime_selection', {}).get('GPU_UUID', 'GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe'),
            idle_memory_MiB_max=512, idle_utilization_percent_max=5, compute_processes_allowed=0),
        closed_loop=dict(initial_indices=list(range(20)), episode_horizon=300, stabilization_steps=5,
            environment_seed=20261022, reset_pairing='all_three_arms_exact_RGB_and_public_state_per_probe_seed_initial',
            original_initial_bank_namespace=True, demonstration_initial_index_pairing=False, historical_results_mixed=False),
        continuation=dict(comparisons=['B_fomaml-A_original', 'B_fomaml-C_pooled_bc'],
            minimum_gain_successes_per_120=6, per_seed_net_nonnegative=True,
            strict_winning_seeds_at_least=2, per_probe_net_successes_minimum=-3,
            denominator_per_probe=60, development_gate_only=True,
            active_SPT_acceptance=False, validation_auto_unlock=False, heldout_auto_unlock=False),
        budgets=budget(), allowed_experimental_stage='source_probe_only',
        prohibited_tasks=[2, 6, 5, 8, 9], qualification_reserved_final_allowed=False,
        source_probe_gate_pass_required_before_new_validation_protocol=True,
        validation_pass_required_before_new_heldout_protocol=True,
        later_G_H='new independently frozen protocols/cohorts/bindings; no authority in this config',
        validation_history='tasks2/6 already used in historicalG; remain development data',
        independent_training_and_closed_loop_audits_required=True,
        execution_authorized=False, current_payload_reads=0, current_training_updates=0, current_native_steps=0,
        no_effect_based_early_stop=True, no_automatic_research_retry=True,
        output=str(ROOT / 'results/libero-v3-source-abc-20261123-v1'),
        checkpoints=str(ROOT / 'checkpoints/libero-v3-source-abc-20261123-v1'))


def validate_freeze(config=CONFIG, binding=FREEZE):
    cfg = json.loads(Path(config).read_text())
    require(json.dumps(cfg, sort_keys=True) == json.dumps(make_science(), sort_keys=True), 'ABC frozen scientific scope differs')
    b = json.loads(Path(binding).read_text())
    require(b['status'] == 'scientific_frozen_execution_not_bound' and b['science'] == pin(config), 'ABC scientific-only binding required')
    for item in b['dependencies']:
        require(is_code_or_definition_path(item['path']), 'scientific closure excludes research artifacts')
    validation_root = ROOT / 'logs/libero-v3-abc-scientific-freeze-20261123-v1'
    for item in b['validation']:
        require(Path(item['path']).parent == validation_root and Path(item['path']).suffix in ['.log', '.xml', '.json'],
            'only this phase synthetic/runtime evidence may be hashed as validation')
    for item in b['dependencies'] + b['validation']:
        require(Path(item['path']).suffix.lower() not in ['.h5', '.hdf5', '.pt', '.pth', '.npz', '.npy', '.pruned_init'], 'research payload excluded from scientific closure')
        require(pin(item['path']) == item, 'ABC dependency changed: ' + item['path'])
    selected, historical = scientific_code_inputs()
    require(b['historical_provenance_not_reopened'] == historical, 'historical declared pins changed')
    closure = {r['path']: r['sha256'] for r in b['dependencies']}
    require({r['path']: r['sha256'] for r in selected}.items() <= closure.items(), 'ABC code/definition component closure missing')
    item = pin(parent.binding_path('handoff'))
    require(closure.get(item['path']) == item['sha256'], 'declared lineage binding unbound')
    for name in CODE + INPUTS:
        item = pin(ROOT / name)
        require(closure.get(item['path']) == item['sha256'], 'ABC code/metadata unbound')
    return cfg, b


class SourcePartitionGate:
    """Planning/receipt state only. Never opens a file or unlocks later stages."""
    def __init__(self, probe):
        require(type(probe) is int and probe in [0, 1], 'fixed probe0/1 required')
        self.probe = probe
        self.completed = set()

    def mark_completed(self, seed, arm, updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS and type(updates) is int and updates == 500, 'completed500 identity required')
        require((seed, arm) not in self.completed, 'duplicate adaptation completion')
        self.completed.add((seed, arm))

    def plan_admits(self, task, role, purpose, index=None):
        if type(task) is not int or task not in SOURCES:
            raise PermissionError('validation/held-out/qualification stage remains sealed')
        ranges = dict(meta_support=range(30), meta_query=range(30, 50), source_initial_0_19=range(20))
        if index is not None and (type(index) is not int or role not in ranges or index not in ranges[role]):
            raise PermissionError('demonstration or initial-state index outside role')
        if purpose == 'source_update' and task != self.probe and role in ['meta_support', 'meta_query']:
            return True
        if purpose == 'probe_adaptation' and task == self.probe and role == 'meta_support':
            return True
        if purpose == 'probe_readout' and task == self.probe and role == 'meta_query' and len(self.completed) == 9:
            return True
        if purpose == 'closed_loop' and task == self.probe and role == 'source_initial_0_19' and len(self.completed) == 9:
            return True
        raise PermissionError('fold data role or completion gate denied')

    def read(self, loader, *, task, role, purpose):
        self.plan_admits(task, role, purpose)
        require_execution_binding()


def require_execution_binding(*_args, **_kwargs):
    raise PermissionError('scientific freeze is not a source payload, training or environment execution binding')


def episodes():
    return [dict(probe_task=t, seed=s, arm=a, initial_state_index=i,
        episode_id=f'{t}-{s}-{a}-{i:02d}') for t in [0, 1] for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    planned = episodes()
    require(len(rows) == 360 and all(all(row[k] == v for k, v in job.items())
        and all(type(row.get(k)) is int for k in ['probe_task', 'seed', 'initial_state_index'])
        and type(row.get('success')) is bool for row, job in zip(rows, planned)), 'complete paired360 boolean coverage required')
    totals = {a: sum(r['success'] for r in rows if r['arm'] == a) for a in ARMS}
    comparisons = {}
    for other in [ARMS[0], ARMS[2]]:
        nets = {str(s): sum(int(r['success']) * (1 if r['arm'] == ARMS[1] else -1)
            for r in rows if r['seed'] == s and r['arm'] in [ARMS[1], other]) for s in SEEDS}
        by_probe = {str(t): sum(int(r['success']) * (1 if r['arm'] == ARMS[1] else -1)
            for r in rows if r['probe_task'] == t and r['arm'] in [ARMS[1], other]) for t in [0, 1]}
        net = totals[ARMS[1]] - totals[other]
        gates = dict(net_at_least6=net >= 6, each_seed_nonregressing=all(n >= 0 for n in nets.values()),
            at_least2_strict_winning_seeds=sum(n > 0 for n in nets.values()) >= 2,
            each_probe_not_below_minus3=all(n >= -3 for n in by_probe.values()))
        comparisons[other] = dict(net=net, per_seed=nets, per_probe=by_probe, gates=gates, passed=all(gates.values()))
    return dict(stage='source_internal_probe', totals=totals, comparisons=comparisons,
        passed=all(v['passed'] for v in comparisons.values()), validation_authorized=False,
        heldout_authorized=False, active_SPT_accepted=False, module_registered=False)
