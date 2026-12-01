"""Bind and launch one explicitly authorized source200 restart, then CPU audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_outer200_execution_v3 as e
from experiments.libero_process_watchdog_v2 import launch


def prepare():
    if e.BINDING.exists():
        e.preflight(e.BINDING)
        return e.BINDING
    original, prior = e.parent.preflight(e.parent.BINDING)
    cfg = e.effective_config(original)
    e.require(not Path(cfg['output']).exists() and not Path(cfg['checkpoints']).exists(),
              'exclusive new restart namespaces required')
    validation = e.validation_pins([e.LOG/n for n in sorted(e.VALIDATION_NAMES)])
    e.verify_validation(validation)
    e.durable_json(e.RECOVERY, e.recovery_manifest(original))
    e.durable_json(e.CONTRACT, e.contract(cfg))
    e.durable_json(e.AUTH, e.authority(cfg))
    deps = {r['path']: r for r in prior['code_dependencies']}
    for path in [e.ROOT/n for n in e.CODE+[e.TEST,e.DOC,e.WATCHDOG_TEST]] + [e.RECOVERY,e.CONTRACT,e.AUTH,e.parent.BINDING]:
        item = e.pin(path)
        e.require(item['path'] not in deps or deps[item['path']] == item, 'original dependency conflict')
        deps[item['path']] = item
    e.durable_json(e.BINDING, dict(status='bound_outer200_authorized_full_restart_before_payload',
        science=e.pin(e.science.CONFIG), scientific_freeze=e.pin(e.science.FREEZE),
        parent_binding=e.pin(e.parent.BINDING), recovery=e.pin(e.RECOVERY),
        contract=e.pin(e.CONTRACT), authorization=e.pin(e.AUTH),
        code_dependencies=[deps[k] for k in sorted(deps)], validation=validation,
        declared_inputs=e.declared_inputs(cfg), payload_reads_before_binding=0,
        payload_SHA_before_binding=0, real_training_started=False, physical_steps=0))
    e.preflight(e.BINDING)
    return e.BINDING


def execute(binding, log):
    cfg, _ = e.preflight(binding)
    log = Path(log)
    log.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES':'0', 'MUJOCO_EGL_DEVICE_ID':'0',
        'MUJOCO_GL':'egl', 'CUBLAS_WORKSPACE_CONFIG':':4096:8', 'OMP_NUM_THREADS':'1',
        'MKL_NUM_THREADS':'1', 'OPENBLAS_NUM_THREADS':'1', 'PYTHONHASHSEED':'0'}
    records = []
    try:
        for module, cpu in [('run_libero_v3_outer200_v3',False), ('audit_libero_v3_outer200_v3',True)]:
            environment = {**env, 'CUDA_VISIBLE_DEVICES':''} if cpu else env
            records.append(launch([sys.executable, '-m', 'experiments.'+module, '--binding', str(binding)],
                console=log/('audit.log' if cpu else 'primary.log'), environment=environment,
                seconds=1800 if cpu else cfg['runtime']['training_and_cache_wall_seconds_max'],
                rss_limit=cfg['runtime']['RSS_limit_bytes']))
        result = dict(status='complete_outer200_restart_training_and_independent_audit',
            processes=records, completion=e.pin(Path(cfg['output'])/'train/completion.json'),
            recovery=e.pin(e.RECOVERY), physical_steps=0, validation_unlocked=False, heldout_unlocked=False)
        e.durable_json(log/'pipeline.json', result)
        return result
    except BaseException as error:
        e.durable_json(log/'stopped.json', dict(status='stopped_no_retry', error=repr(error), processes=records))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-binding', action='store_true')
    parser.add_argument('--run-stage', action='store_true')
    parser.add_argument('--binding', type=Path, default=e.BINDING)
    parser.add_argument('--log', type=Path)
    args = parser.parse_args()
    if args.prepare_binding:
        print(json.dumps(dict(status='bound_outer200_restart_before_payload', binding=str(prepare()))))
    elif args.run_stage:
        e.require(args.log is not None, 'persistent exclusive log directory required')
        print(json.dumps(execute(args.binding, args.log)))
    else:
        parser.error('explicit --prepare-binding or --run-stage required')
