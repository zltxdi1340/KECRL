"""Explicit GPU0 evaluation revision; original v7 science/training stay immutable."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from experiments import libero_random_shift_execution_v7 as parent

ROOT, require, pin, write_new = parent.ROOT, parent.require, parent.pin, parent.write_new
ARMS, SEEDS = parent.ARMS, parent.SEEDS
CONFIG = ROOT / 'configs/libero-task7-random-shift-gpu0-evaluation_v7.json'
TRAIN_BINDING = ROOT / 'configs/libero-task7-random-shift-training-binding_v7.json'
OUTPUT = ROOT / 'results/libero-task7-random-shift-gpu0-evaluation-20261120-v7'
CODE = ['experiments/libero_random_shift_gpu0_evaluation_v7.py',
        'experiments/run_libero_random_shift_gpu0_v7.py',
        'experiments/audit_libero_random_shift_gpu0_v7.py',
        'experiments/execute_libero_random_shift_gpu0_v7.py']


def binding_path(stage):
    require(stage in ['handoff', 'full'], 'evaluation stages only; no retraining')
    return ROOT / f'configs/libero-task7-random-shift-gpu0-{stage}-binding_v7.json'


def make_manifest(cfg):
    training = Path(cfg['output']) / 'train'
    environment = {**cfg['runtime_environment'], 'CUDA_VISIBLE_DEVICES': '0', 'MUJOCO_EGL_DEVICE_ID': '0'}
    return dict(kind='libero_random_shift_v7_gpu0_evaluation_revision', version=1,
        original_science=pin(parent.science.CONFIG), original_freeze=pin(parent.science.FREEZE),
        training_binding=pin(TRAIN_BINDING), training=pin(training / 'training.json'),
        training_audit=pin(training / 'independent-audit.json'), training_completion=pin(training / 'completion.json'),
        physical_gpu=0, GPU_UUID=cfg['runtime_selection']['GPU_UUID'], runtime_environment=environment,
        output=str(OUTPUT), training_updates=0, prefix_tolerance=0, RGB_tolerance=0,
        model_selection='all_six_original_audited_last500',
        allowed_config_changes=['runtime_environment', 'output', 'numeric.eval_device'],
        full_requires_new_binding_and_audited_handoff_pass=True)


def merge_config(cfg, manifest):
    require(manifest == make_manifest(cfg), 'GPU0 evaluation revision differs from exact allowed changes')
    result = deepcopy(cfg)
    result['runtime_environment'] = manifest['runtime_environment'].copy()
    result['output'] = manifest['output']
    result['numeric']['eval_device'] = 'physical_GPU0_renderer_and_policy_both_arms'
    return result


def validate_config(config=CONFIG):
    cfg, old = parent.preflight(parent.science.CONFIG, TRAIN_BINDING, 'train')
    manifest = json.loads(Path(config).read_text())
    result = merge_config(cfg, manifest)
    proof = json.loads(Path(manifest['training_completion']['path']).read_text())
    audit = json.loads(Path(manifest['training_audit']['path']).read_text())
    require(proof == dict(status='complete_audited_postgrasp_training',
        audit=manifest['training_audit'], training=manifest['training']), 'audited training receipt differs')
    require(audit['status'] == 'passed_independent_postgrasp_training_audit'
        and audit['actual_optimizer_updates'] == 3000 and audit['new_training_updates'] == 0
        and audit['science'] == manifest['original_science'] and audit['binding'] == manifest['training_binding']
        and audit['result'] == manifest['training'], 'original training audit provenance differs')
    return result, manifest, old


def authorization(cfg, manifest, config, stage):
    training = json.loads(Path(manifest['training']['path']).read_text())
    return dict(user_approved=True,
        user_instruction='改用当前空闲的 GPU0，另建评估绑定后继续',
        conditional_full_basis='Previously authorized 120 source development episodes only after the unchanged audited handoff gate passes.',
        stage=stage, config=pin(config), tasks=[7], physical_gpu=0, GPU_UUID=manifest['GPU_UUID'],
        float32=True, TF32=False, AMP=False, no_automatic_research_retry=True,
        training_updates=0, hdf5_allowed=False, sealed_roles_allowed=[],
        caps=parent.caps(cfg, stage), initial_indices=list(range(19 if stage == 'handoff' else 20)),
        source_paths=[s['source']['path'] for s in cfg['handoff_sources']] if stage == 'handoff' else [],
        checkpoint_paths=[r['checkpoint']['path'] for r in training['models']],
        observation_fields=list(parent.SHAPES), prefix_tolerance=0, RGB_tolerance=0)


def preflight(config, binding, stage):
    require(stage in ['handoff', 'full'], 'GPU0 revision cannot train')
    cfg, manifest, old = validate_config(config)
    b = json.loads(Path(binding).read_text())
    require(b['status'] == 'bound_before_v7_gpu0_evaluation_payload' and b['stage'] == stage
        and b['config'] == pin(config), 'new GPU0 evaluation binding required')
    for item in b['code_dependencies'] + b['validation']:
        require(pin(item['path']) == item, 'GPU0 evaluation dependency changed: ' + item['path'])
    closure = {r['path']: r['sha256'] for r in b['code_dependencies']}
    require({r['path']: r['sha256'] for r in old['code_dependencies']}.items() <= closure.items(),
        'original v7 dependency closure missing')
    for relative in CODE:
        path = ROOT / relative
        require(closure.get(str(path)) == pin(path)['sha256'], 'GPU0 evaluation code unbound')
    for item in [pin(config), *[manifest[k] for k in ['training', 'training_audit', 'training_completion']]]:
        require(closure.get(item['path']) == item['sha256'], 'GPU0 evaluation input metadata unbound')
    item = b['authorization']
    require(pin(item['path']) == item and json.loads(Path(item['path']).read_text()) == authorization(cfg, manifest, config, stage),
        'GPU0 evaluation authorization differs')
    if stage == 'full':
        require(b['handoff_completion'] == checked_handoff(cfg, config), 'current GPU0 handoff gate required')
    return cfg, manifest, b


def checked_handoff(cfg, config):
    base = Path(cfg['output']) / 'handoff'
    proof = json.loads((base / 'completion.json').read_text())
    require(proof['status'] == 'complete_audited_postgrasp_handoff' and proof['decision']['passed'] is True,
        'GPU0 handoff gate has not admitted full evaluation')
    require(proof['result'] == pin(base / 'result.json') and proof['audit'] == pin(base / 'independent-audit.json'),
        'GPU0 handoff receipt changed')
    result = json.loads((base / 'result.json').read_text())
    audit = json.loads((base / 'independent-audit.json').read_text())
    require(audit['status'] == 'passed_independent_postgrasp_handoff_audit' and audit['config'] == pin(config)
        and audit['binding'] == pin(binding_path('handoff')) and audit['result'] == proof['result'],
        'GPU0 handoff independent audit differs')
    jobs = parent.problems(cfg, 'handoff')
    require(len(result['episodes']) == len(jobs) and all(all(row[k] == v for k, v in job.items())
        for row, job in zip(result['episodes'], jobs)), 'GPU0 handoff coverage differs')
    decision = parent.decision(result['episodes'], 'handoff')
    require(decision == result['decision'] == audit['decision'] == proof['decision'] and decision['passed'] is True,
        'GPU0 handoff decision differs')
    return pin(base / 'completion.json')
