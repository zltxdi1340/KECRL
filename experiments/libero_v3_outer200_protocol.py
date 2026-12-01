"""Scientific source200 definitions and invented planning; no payload authority."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import torch

from experiments import libero_v3_context_free_abc_protocol as parent

ROOT, require, pin, write_new = parent.ROOT, parent.require, parent.pin, parent.write_new
ARMS, SOURCES = tuple(parent.ARMS), tuple(parent.SOURCES)
SEEDS = (2026112701, 2026112702, 2026112703)
LEGACY_SEEDS = tuple(parent.SEEDS)
OLD_SEEDS = LEGACY_SEEDS + (2026112601, 2026112602, 2026112603, 2026112604, 2026112605, 2026112606)
OUTER_UPDATES = 200
CONFIG = ROOT / 'configs/libero-v3-outer200-science_v1.json'
FREEZE = ROOT / 'configs/libero-v3-outer200-scientific-freeze_v1.json'
PARENT_BINDING = ROOT / 'configs/libero-v3-context-free-replication-eval-binding_v2.json'
PRIOR_RESULT = ROOT / 'docs/libero-v3-context-free-final-seed-results-2026-11-26.md'
LOG = ROOT / 'logs/libero-v3-outer200-scientific-freeze-20261127-v1'
CODE = ['experiments/libero_v3_outer200_protocol.py',
    'src/algorithms/libero_bc_fomaml_context_free_outer200.py']
TEST = 'tests/test_libero_v3_outer200_protocol.py'
DOC = 'docs/libero-v3-outer200-plan-2026-11-27.md'


def parent_definitions():
    declared = json.loads(PARENT_BINDING.read_text())
    require(declared['status'] == 'bound_context_free_replication_eval_before_payload', 'wrong parent declaration')
    require(all(parent.old.is_code_or_definition_path(x['path']) for x in declared['code_dependencies']),
        'no research payload in scientific closure')
    return declared['code_dependencies']


def budget():
    value = deepcopy(json.loads(parent.CONFIG.read_text())['budgets'])
    p = 1499144
    value.update(source_outer_optimizer_updates=2400, source_outer_updates_B_prime=1200,
        source_outer_updates_C_prime=1200, source_data_gradient_calls=19200,
        disposable_source_sgd_updates=4800, identity_pullback_vectors=9600,
        source_task_gradient_coordinates=9600*p, source_gradient_coordinates=19200*p,
        source_inner_coordinate_writes=4800*p, generator_optimizer_coordinate_writes=2400*p,
        training_forwards=28200, policy_forwards_training_and_query_max=28200,
        spatial_readout_calls_training_and_query_max=56400)
    del value['source_last50_checkpoints']
    value['source_last200_checkpoints'] = 12
    return value


def _metadata():
    return dict(parent_science=pin(parent.CONFIG), parent_scientific_freeze=pin(parent.FREEZE),
        parent_evaluation_definition=pin(PARENT_BINDING), rationale=pin(PRIOR_RESULT),
        hypothesis='increased shared source optimization budget; not proof of convergence or elimination of seed variance',
        primary_comparison='new A/B-prime200/C-prime200 only; no historical outcome substitution',
        causal_boundary='new seed cohort; no concurrent50-step endpoint evaluation; historical50 comparison is descriptive',
        source_updates_old=50, source_updates_new=200, endpoint_selection=False,
        cosine_schedule=False, EMA=False, FiLM=False, inner_horizon_changed=False,
        task_support_SGD_steps=1, target_Adam_steps=500,
        seed_selection='user-suggested fixed2026112701/02/03 before any payload or model screening',
        seed_candidates_screened=0, campaigns=1, automatic_seed_extension=False,
        known_source_tasks_and_initials=True, source_development_not_unseen_task_confirmation=True,
        historical_failed_gates_preserved=True, historical_results_pooled=False,
        current_phase='scientific_freeze_and_zero_research_synthetic_only',
        new_execution_layer_and_bindings_required=True,
        sampling='actual new seeds and unchanged RNG formulas;200 schedule extends the identical50-step prefix',
        telemetry=dict(task_records=9600, update_records=2400,
            per_task=['task_id','support_loss','query_loss','support_gradient_norm','query_gradient_norm',
                'task_gradient_norm','support_clip_applied','support_clip_scale','support_clip_triggered'],
            source_mean_gradient='preclip L2 norm', clipping='actual scale<1, epsilon1e-6 retained; C support clipping not applied',
            variance='RMS dispersion across four sampled task gradients; not across seeds or a convergence certificate',
            extra_norm_reductions_B=4800, extra_norm_reductions_C=14400,
            extra_norm_reductions_total=19200, extra_forwards=0, extra_autograd_calls=0,
            norm_count_unit='complete gradient-tuple L2 evaluations, not primitive tensor operations or kernels',
            extra_gradient_coordinate_visits=19200*1499144,
            extra_optimizer_updates=0, extra_data_reads=0, extra_model_parameters=0,
            computation_overhead='detached norm reductions, scalar synchronization and serialization are not zero time/FLOPs',
            changes_loss_or_sampling_or_gate=False, selects_checkpoint=False,
            missing_or_nonfinite='reject', C_support_frequency_without_events=None),
        stop='one fully audited campaign; no automatic retuning, seed extension or later partition unlock')


def changes():
    return dict(kind='libero_v3_context_free_outer200_source_ablation', seeds=list(SEEDS),
        output=str(ROOT/'results/libero-v3-outer200-20261127-v1'),
        checkpoints=str(ROOT/'checkpoints/libero-v3-outer200-20261127-v1'),
        comparison_interpretation='source outer-budget ablation on known development tasks; not a demonstrated mechanism',
        source_learner='src.algorithms.libero_bc_fomaml_context_free_outer200.ContextFreeOuter200Learner',
        source_endpoints='last200_only')


def _different_paths(left, right, prefix=''):
    if isinstance(left, dict) and isinstance(right, dict):
        result = set()
        for key in left.keys() | right.keys():
            name = prefix + key
            if key not in left or key not in right:
                result.add(name)
            else:
                result |= _different_paths(left[key], right[key], name + '.')
        return result
    return {prefix.rstrip('.')} if type(left) is not type(right) or left != right else set()


def _expected():
    original = json.loads(parent.CONFIG.read_text())
    cfg = deepcopy(original)
    cfg.update(changes())
    cfg['source_optimizer'].update(outer_updates=200, updates_per_seed_fold_learned_arm=200,
        total_B_prime=1200, total_C_prime=1200)
    cfg['budgets'] = budget()
    cfg['persistence']['checkpoints'] = 'source last200 and target last500 only; no checkpoint selection'
    cfg['outer_200'] = _metadata()
    return original, cfg


def assert_fixed_method(cfg):
    original, expected = _expected()
    require(type(cfg) is dict and set(cfg) == set(expected), 'outer200 schema changed')
    # JSON's equality would otherwise accept integer seeds replaced with floats.
    require(json.dumps(cfg, sort_keys=True) == json.dumps(expected, sort_keys=True), 'fixed outer200 definition changed')
    require(all(type(s) is int for s in cfg['seeds']) and not set(SEEDS) & set(OLD_SEEDS), 'fresh exact integer seeds only')
    return _different_paths(original, {k:cfg[k] for k in original})


def make_science():
    _, cfg = _expected()
    assert_fixed_method(cfg)
    return cfg


def schedule(seed, probe, sizes, *, source):
    require(type(seed) is int and seed in SEEDS and type(probe) is int and probe in (0,1)
        and type(source) is bool and type(sizes) is dict, 'typed fixed schedule identity')
    wanted = {f'{t}:{r}' for t in SOURCES if t != probe for r in ('meta_support','meta_query')} if source else {'support'}
    require(set(sizes) == wanted and all(type(v) is int and 1 <= v <= 1024 for v in sizes.values()),
        'only admitted source4 roles or target support, bounded windows')
    rng = torch.Generator().manual_seed(seed + probe*(100000 if source else 10000) + (1000003 if source else 777))
    keys = sorted(sizes, key=lambda k:(int(k.split(':')[0]), ['meta_support','meta_query'].index(k.split(':')[1]))) if source else sorted(sizes)
    return [{key:torch.randint(sizes[key],(8,),generator=rng).tolist() for key in keys}
        for _ in range(200 if source else 500)]


class SourcePartitionGate(parent.SourcePartitionGate):
    """Inherit unchanged field/fold rules; admit actual source200 receipts."""
    def source_complete(self, seed, arm, updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS[1:]
            and type(updates) is int and updates == 200 and not self.target_started
            and (seed,arm) not in self.source_completed, 'source200 completion identity')
        self.source_completed.add((seed,arm))

    def target_complete(self, seed, arm, updates):
        require(type(seed) is int and seed in SEEDS and arm in ARMS and type(updates) is int
            and updates == 500 and len(self.source_completed) == 6
            and (seed,arm) not in self.target_completed, 'target500 completion identity')
        self.target_started = True
        self.target_completed.add((seed,arm))

    def read(self, loader, *, task, role, purpose, index=None):
        self.plan_admits(task, role, purpose, index)
        require_execution_binding()
        return loader()


def require_execution_binding(*_args, **_kwargs):
    raise PermissionError('outer200 science only: new execution binding required; no research reads or launch')


def episodes():
    return [dict(probe_task=t, seed=s, arm=a, initial_state_index=i,
        episode_id=f'{t}-{s}-{a}-{i:02d}') for t in (0,1) for s in SEEDS for a in ARMS for i in range(20)]


def decision(rows):
    planned = episodes()
    require(len(rows) == 360 and all(all(type(row.get(k)) is type(v) and row.get(k) == v
        for k,v in job.items()) and type(row.get('success')) is bool for row,job in zip(rows,planned)),
        'complete ordered new360 booleans required')
    mapping = dict(zip(SEEDS,LEGACY_SEEDS))
    result = parent.decision([dict(row, seed=mapping[row['seed']],
        episode_id=f"{row['probe_task']}-{mapping[row['seed']]}-{row['arm']}-{row['initial_state_index']:02d}") for row in rows])
    for item in result['comparisons'].values():
        item['per_seed'] = {str(s):item['per_seed'][str(mapping[s])] for s in SEEDS}
    result.update(stage='context_free_outer200_source_development_ablation', primary_cohort='new_outer200_360_only',
        historical_results_pooled=False, prior_failed_gates_preserved=True, qualification_authorized=False,
        Knowledge_updated=False)
    return result


def _proof(validation):
    require(bool(validation), 'synthetic proof required')
    for item in validation:
        path = Path(item['path'])
        require(path.parent == LOG and path.suffix in ('.json','.log','.xml'), 'only current scientific validation metadata')
        require(pin(path) == item, 'validation changed')
    item = next((x for x in validation if Path(x['path']).name == 'verification.json'), None)
    require(item is not None, 'machine verification required')
    proof = json.loads(Path(item['path']).read_text())
    require(proof['status'] == 'passed_outer200_science_and_zero_research_synthetic'
        and proof['research_payload_reads'] == proof['research_payload_SHA'] == proof['real_optimizer_updates']
        == proof['real_native_steps'] == 0 and proof['environment_passed'] and proof['tests_passed'] > 0,
        'zero research proof required')
    require({x['path'] for x in proof['tested_code']} == {str(ROOT/n) for n in CODE+[TEST,DOC]}
        and all(pin(x['path']) == x for x in proof['tested_code']), 'all current components tested')
    require(len(proof['prefix50']) == 2, 'two learned-arm source50 equivalence proofs required')
    for arm, item in zip(ARMS[1:], proof['prefix50']):
        require(Path(item['path']).parent == LOG and pin(item['path']) == item, 'current source50 prefix proof')
        row = json.loads(Path(item['path']).read_text())
        require(row['arm'] == arm and row['updates'] == 50 and row['actual_new_seed'] == SEEDS[0]
            and row['model_and_Adam_bytes_identical'] and row['sampling_prefix_identical']
            and row['research_payload_reads'] == 0, 'source50 behavior changed')
    require(len(proof['isomorphism']) == 3, 'three current blank-model proofs required')
    for seed, item in zip(SEEDS, proof['isomorphism']):
        require(Path(item['path']).parent == LOG and pin(item['path']) == item,
            'three current blank-model proofs')
        row = json.loads(Path(item['path']).read_text())
        require(row['seed'] == seed and row['trainable_parameters'] == 1499144 and row['context_parameters'] == 0
            and row['schemas_identical'] and len(set(row['initial_state_hashes'])) == 1
            and row['independent_parameter_storage'] and row['frozen_parameters_excluded']
            and row['research_payload_reads'] == 0, 'blank three-arm isomorphism')
    item = proof['synthetic_flow']
    require(Path(item['path']).parent == LOG and pin(item['path']) == item, 'current invented flow proof')
    row = json.loads(Path(item['path']).read_text())
    expected = dict(new_seeds=list(SEEDS),source_updates=2400,data_gradient_calls=19200,inner_SGD=4800,
        identity_pullbacks=9600,target_updates=9000,boolean_episodes=360,telemetry_task_records=9600,
        telemetry_update_records=2400,telemetry_extra_norm_reductions=19200,probe_query_loader_calls=0,
        research_payload_reads=0,real_optimizer_updates=0,real_native_steps=0,
        all_fail_gate_passed=False,exact_boundary_gate_passed=True)
    require(all(type(row.get(k)) is type(v) and row.get(k) == v for k,v in expected.items()), 'complete invented2400/9000 flow required')


def freeze(validation):
    require(not CONFIG.exists() and not FREEZE.exists(), 'scientific definitions cannot be overwritten')
    _proof(validation)
    parent.validate_freeze()
    deps = {x['path']:x for x in parent_definitions()}
    for item in deps.values():
        require(pin(item['path']) == item, 'parent definition changed: ' + item['path'])
    for path in [ROOT/n for n in CODE+[TEST,DOC]] + [parent.CONFIG,parent.FREEZE,PARENT_BINDING,PRIOR_RESULT]:
        item = pin(path)
        require(item['path'] not in deps or deps[item['path']] == item, 'immutable closure conflict')
        deps[item['path']] = item
    write_new(CONFIG, make_science())
    deps[str(CONFIG)] = pin(CONFIG)
    write_new(FREEZE, dict(status='scientific_frozen_execution_not_bound',science=pin(CONFIG),
        dependencies=[deps[k] for k in sorted(deps)],validation=validation,
        research_payload_reads=0,research_payload_SHA=0,real_training_updates=0,real_native_steps=0))
    return validate_freeze()


def validate_freeze():
    cfg = json.loads(CONFIG.read_text())
    value = json.loads(FREEZE.read_text())
    require(cfg == make_science() and value['science'] == pin(CONFIG)
        and value['status'] == 'scientific_frozen_execution_not_bound', 'outer200 freeze changed')
    require(value['research_payload_reads'] == value['research_payload_SHA']
        == value['real_training_updates'] == value['real_native_steps'] == 0, 'science executed research')
    require(all(parent.old.is_code_or_definition_path(x['path']) for x in value['dependencies']), 'raw payload in closure')
    for item in value['dependencies'] + value['validation']:
        require(pin(item['path']) == item, 'dependency changed: ' + item['path'])
    _proof(value['validation'])
    closure = {x['path']:x['sha256'] for x in value['dependencies']}
    require({x['path']:x['sha256'] for x in parent_definitions()}.items() <= closure.items(), 'complete parent closure required')
    for path in [ROOT/n for n in CODE+[TEST,DOC]] + [CONFIG,parent.CONFIG,parent.FREEZE,PARENT_BINDING,PRIOR_RESULT]:
        require(closure.get(str(path)) == pin(path)['sha256'], 'unbound component')
    return cfg, value
