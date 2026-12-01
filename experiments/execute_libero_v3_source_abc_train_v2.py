"""One controlled source training, fresh CPU audit, then prepare eval only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_source_abc_training_v2 as e
from experiments.execute_libero_v3_source_abc import launch


def execute(binding, log, validation):
    cfg, _ = e.preflight(binding, 'train')
    log = Path(log).resolve()
    e.require(log.is_relative_to(e.ROOT / 'logs'), 'persistent project log directory required')
    log.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'MUJOCO_EGL_DEVICE_ID': '0', 'MUJOCO_GL': 'egl',
        'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
    records = []
    try:
        for module, audit in [('run_libero_v3_source_abc_train_v2', False), ('audit_libero_v3_source_abc_train_v2', True)]:
            env = {**environment, 'CUDA_VISIBLE_DEVICES': ''} if audit else environment
            seconds = 1800 if audit else cfg['runtime']['training_and_cache_wall_seconds_max']
            records.append(launch([sys.executable, '-m', 'experiments.' + module, '--binding', str(binding)],
                console=log / ('audit.log' if audit else 'primary.log'), environment=env, seconds=seconds,
                rss_limit=cfg['runtime']['RSS_limit_bytes']))
        receipt = e.training_receipt(cfg)
        evaluation = e.prepare('eval', validation)
        result = dict(status='complete_no_probe_query_training_audited_eval_binding_prepared', processes=records,
            training_completion=receipt, evaluation_binding=e.pin(evaluation), evaluation_episodes_executed=0,
            probe_query_reads=0, initial_rows_decoded=0, native_steps=0,
            validation_authorized=False, heldout_authorized=False, qualification_authorized=False)
        e.write_new(log / 'pipeline.json', result); return result
    except BaseException as error:
        e.write_new(log / 'stopped.json', dict(status='stopped_no_retry', error=repr(error), processes=records)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--log', type=Path)
    parser.add_argument('--prepare-binding', action='store_true')
    args = parser.parse_args()
    validation = [e.pin(path) for path in json.loads(args.validation.read_text())]
    e.require(args.binding.resolve() == e.binding_path('train'), 'explicit new v2 train binding required')
    if args.prepare_binding:print(json.dumps(dict(status='v2_bound_before_payload', binding=e.pin(e.prepare('train', validation)))))
    else:
        e.require(args.log is not None, 'new run log required')
        print(json.dumps(execute(args.binding.resolve(), args.log, validation)))
