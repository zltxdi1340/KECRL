"""Versioned approved prefix revision, inheriting immutable GPU0/training closure."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from experiments import libero_random_shift_gpu0_evaluation_v7 as prior
from experiments.libero_random_shift_prefix_gate_v7r2 import POLICY

ROOT, require, pin, write_new = prior.ROOT, prior.require, prior.pin, prior.write_new
base = prior.parent
ARMS, SEEDS, SHAPES = base.ARMS, base.SEEDS, base.SHAPES
previous, problems, decision, make_policy = base.previous, base.problems, base.decision, base.make_policy
CONFIG = ROOT / 'configs/libero-task7-random-shift-prefix_v7r2.json'
OUTPUT = ROOT / 'results/libero-task7-random-shift-prefix-20261120-v7r2'
CODE = ['experiments/libero_random_shift_prefix_gate_v7r2.py', 'experiments/libero_random_shift_prefix_execution_v7r2.py',
    'experiments/run_libero_random_shift_prefix_v7r2.py', 'experiments/audit_libero_random_shift_prefix_v7r2.py',
    'experiments/execute_libero_random_shift_prefix_v7r2.py']


def caps(cfg, stage):
    return cfg[stage + '_caps']


def binding_path(stage):
    require(stage in ['handoff', 'full'], 'evaluation stages only')
    return ROOT / f'configs/libero-task7-random-shift-prefix-{stage}-binding_v7r2.json'


def make_manifest(old):
    return dict(kind='libero_v7_approved_segmented_prefix_gate', version=2,
        prior_config=pin(prior.CONFIG), prior_binding=pin(prior.binding_path('handoff')),
        prior_stop=pin(Path(old['output']) / 'handoff/failure.json'),
        approved_proposal=pin(ROOT / 'docs/libero-task7-random-shift-prefix-revision-proposal-v7-2026-11-20.md'),
        original_science=old['original_science'], training=old['training'], training_audit=old['training_audit'],
        training_completion=old['training_completion'], physical_gpu=0, GPU_UUID=old['GPU_UUID'],
        runtime_environment=old['runtime_environment'], output=str(OUTPUT), prefix_gate=deepcopy(POLICY),
        new_training_updates=0, previous_native_steps=1072, new_handoff_native_step_cap=15980,
        full_requires_new_binding_and_audited_handoff_pass=True)


def merge_config(cfg, manifest, old):
    require(manifest == make_manifest(old), 'approved prefix revision scope differs')
    result = deepcopy(cfg)
    result['output'] = manifest['output']
    result['prefix_gate'] = deepcopy(POLICY)
    frames = sum(s['anchor_step'] + 1 for s in cfg['handoff_sources'])
    for stage in ['handoff', 'full']:
        count = frames if stage == 'handoff' else 0
        result[stage + '_caps'].update(prefix_reference_frames=count, prefix_pair_comparisons=count,
            prefix_reference_bytes=count * (2 * 128 * 128 * 3 + 9 * 4))
    return result


def validate_config(config=CONFIG):
    cfg, old, binding = prior.preflight(prior.CONFIG, prior.binding_path('handoff'), 'handoff')
    manifest = json.loads(Path(config).read_text())
    return merge_config(cfg, manifest, old), manifest, binding


def authorization(cfg, manifest, config, stage):
    trained = json.loads(Path(manifest['training']['path']).read_text())
    return dict(user_approved=True, user_instruction='批准授权：按前缀渲染门修订提案另绑重跑44条',
        stage=stage, config=pin(config), physical_gpu=0, GPU_UUID=manifest['GPU_UUID'], float32=True, TF32=False, AMP=False,
        tasks=[7], sealed_roles_allowed=[], hdf5_allowed=False, new_training_updates=0,
        no_automatic_research_retry=True, caps=caps(cfg, stage), prefix_gate=deepcopy(POLICY),
        initial_indices=list(range(19 if stage == 'handoff' else 20)), observation_fields=list(SHAPES),
        source_paths=[s['source']['path'] for s in cfg['handoff_sources']] if stage == 'handoff' else [],
        checkpoint_paths=[r['checkpoint']['path'] for r in trained['models']],
        conditional_full_basis='Original conditional120 only after current audited net>=4 and each seed nonregressing')


def preflight(config, binding, stage):
    require(stage in ['handoff', 'full'], 'prefix revision cannot train')
    cfg, manifest, old = validate_config(config)
    b = json.loads(Path(binding).read_text())
    require(b['status'] == 'bound_before_v7r2_prefix_payload' and b['stage'] == stage and b['config'] == pin(config), 'new prefix binding required')
    for item in b['code_dependencies'] + b['validation']:
        require(pin(item['path']) == item, 'prefix dependency changed: ' + item['path'])
    closure = {r['path']: r['sha256'] for r in b['code_dependencies']}
    require({r['path']: r['sha256'] for r in old['code_dependencies']}.items() <= closure.items(), 'prior closure missing')
    for item in [pin(ROOT / name) for name in CODE] + [pin(config), manifest['prior_config'], manifest['prior_binding'],
            manifest['prior_stop'], manifest['approved_proposal'], manifest['training'], manifest['training_audit'], manifest['training_completion']]:
        require(closure.get(item['path']) == item['sha256'], 'prefix code/input metadata unbound')
    item = b['authorization']
    require(pin(item['path']) == item and json.loads(Path(item['path']).read_text()) == authorization(cfg, manifest, config, stage), 'prefix authorization differs')
    if stage == 'full':
        require(b['handoff_completion'] == checked_handoff(cfg, config), 'current prefix handoff gate required')
    return cfg, manifest, b


def checked_handoff(cfg, config):
    folder = Path(cfg['output']) / 'handoff'
    proof = json.loads((folder / 'completion.json').read_text())
    require(proof['status'] == 'complete_audited_postgrasp_handoff' and proof['decision']['passed'] is True, 'prefix handoff gate has not admitted full')
    require(proof['result'] == pin(folder / 'result.json') and proof['audit'] == pin(folder / 'independent-audit.json'), 'prefix handoff receipt changed')
    result = json.loads((folder / 'result.json').read_text())
    audit = json.loads((folder / 'independent-audit.json').read_text())
    require(audit['status'] == 'passed_independent_postgrasp_handoff_audit' and audit['config'] == pin(config)
        and audit['binding'] == pin(binding_path('handoff')) and audit['result'] == proof['result'], 'prefix handoff audit differs')
    jobs = problems(cfg, 'handoff')
    require(len(result['episodes']) == len(jobs) and all(all(row[k] == v for k, v in job.items()) for row, job in zip(result['episodes'], jobs)), 'prefix handoff coverage differs')
    actual = decision(result['episodes'], 'handoff')
    require(actual == result['decision'] == audit['decision'] == proof['decision'] and actual['passed'] is True, 'prefix handoff decision differs')
    return pin(folder / 'completion.json')
