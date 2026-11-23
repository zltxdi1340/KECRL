"""Bind GPU0 stages and execute once; the audited handoff gate controls full120."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from experiments import libero_random_shift_prefix_execution_v7r2 as p
from experiments.execute_libero_random_shift_v7 import launch


def prepare(config, stage, validation):
    cfg, manifest, old = p.validate_config(config)
    proof = p.checked_handoff(cfg, config) if stage == 'full' else None
    binding = p.binding_path(stage)
    if binding.exists():
        p.preflight(config, binding, stage)
        return cfg, manifest, binding
    p.require(not (Path(cfg['output']) / stage).exists(), 'new GPU0 stage required; no retries')
    auth = binding.with_name(binding.name.replace('-binding_', '-authorization_'))
    p.require(not auth.exists(), 'new GPU0 stage authorization required')
    p.write_new(auth, p.authorization(cfg, manifest, config, stage))
    deps = {r['path']: r for r in old['code_dependencies']}
    inputs = [p.ROOT / name for name in p.CODE] + [config, auth,
        p.ROOT / 'tests/test_libero_random_shift_prefix_v7r2.py',
        p.ROOT / 'docs/libero-task7-random-shift-prefix-execution-contract-v7r2-2026-11-20.md',
        p.ROOT / 'configs/libero-task7-random-shift-handoff-binding_v7.json']
    inputs += [manifest[k]['path'] for k in ['original_science','prior_config','prior_binding','prior_stop','approved_proposal',
        'training','training_audit','training_completion']]
    if stage == 'full':
        base = Path(cfg['output']) / 'handoff'
        inputs += [base / name for name in ['result.json', 'independent-audit.json', 'completion.json']]
        inputs += [p.binding_path('handoff')]
    for path in inputs:
        item = p.pin(path)
        p.require(item['path'] not in deps or deps[item['path']] == item, 'GPU0 dependency conflict')
        deps[item['path']] = item
    b = dict(status='bound_before_v7r2_prefix_payload', stage=stage, config=p.pin(config), authorization=p.pin(auth),
        code_dependencies=[deps[k] for k in sorted(deps)], validation=validation,
        at_UTC=datetime.now(timezone.utc).isoformat(), stage_initial_reads_before_binding=0, stage_native_steps_before_binding=0)
    if stage == 'full':
        b['handoff_completion'] = proof
    p.write_new(binding, b)
    p.preflight(config, binding, stage)
    return cfg, manifest, binding


def execute(config, log, validation):
    records = []
    try:
        for stage in ['handoff', 'full']:
            if stage == 'full':
                cfg, _, _ = p.validate_config(config)
                proof = json.loads((Path(cfg['output']) / 'handoff/completion.json').read_text())
                if not proof['decision']['passed']:
                    result = dict(status='candidate_stopped_at_gpu0_handoff_gate', handoff_decision=proof['decision'],
                        full_episodes=0, processes=records)
                    p.write_new(log / 'pipeline.json', result)
                    return result
            cfg, manifest, binding = prepare(config, stage, validation)
            environment = {**os.environ, **cfg['runtime_environment']}
            for module, suffix, seconds in [('run_libero_random_shift_prefix_v7r2', stage, cfg[stage + '_wall_seconds_max']),
                    ('audit_libero_random_shift_prefix_v7r2', stage + '-audit', 1200)]:
                runtime = dict(environment)
                if suffix.endswith('-audit'):
                    runtime['CUDA_VISIBLE_DEVICES'] = ''
                command = [sys.executable, '-m', 'experiments.' + module, '--config', str(config),
                    '--binding', str(binding), '--stage', stage]
                records.append(launch(command, console=log / (suffix + '-console.txt'), environment=runtime, seconds=seconds))
            receipt = json.loads((Path(cfg['output']) / stage / 'completion.json').read_text())
            print(json.dumps(dict(event='gpu0_stage_complete_audited', stage=stage, decision=receipt['decision'])), flush=True)
        result = dict(status='complete_gpu0_conditional_evaluation', full_episodes=120,
            full_decision=receipt['decision'], processes=records)
        p.write_new(log / 'pipeline.json', result)
        return result
    except BaseException as error:
        p.write_new(log / 'pipeline-failure.json', dict(status='gpu0_pipeline_stopped_no_retry', error=repr(error), processes=records))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    args = parser.parse_args()
    validation = [p.pin(path) for path in json.loads(args.validation.read_text())]
    print(json.dumps(execute(args.config, args.log, validation)))
