"""Versioned EGL1 evaluation for the same bound physical GPU0."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType, SimpleNamespace
from unittest.mock import patch

import torch

from experiments import audit_libero_v3_adam_reptile_eval as audit
from experiments import audit_libero_v3_adam_reptile_train_v2 as train_audit
from experiments import libero_v3_adam_reptile_execution as train
from experiments import libero_v3_adam_reptile_freeze as original
from experiments import libero_v3_adam_reptile_protocol as p
from experiments import run_libero_v3_adam_reptile_eval as primary
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_v3_inner_horizon_freeze import dependency_pins
from experiments.libero_v3_inner_horizon_gpu1_evaluation_v2 import egl_identity


BINDING = p.ROOT/'configs/libero-v3-adam-reptile-eval-binding_v2.json'
WHITELIST = p.ROOT/'configs/libero-v3-adam-reptile-eval-whitelist_v2.json'
IMPORT_PROOF = original.VALIDATION/'eval-egl1-import.json'
UUID = 'GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe'
ENV = dict(CUDA_VISIBLE_DEVICES=UUID, MUJOCO_EGL_DEVICE_ID='1', MUJOCO_GL='egl')


def import_check():
    p.require(all(os.environ.get(k) == v for k, v in ENV.items()), 'fixed UUID/EGL1 environment')
    p.require(egl_identity(1)['GPU_UUID'] == UUID, 'EGL1 must resolve to physical GPU0')
    from robosuite.utils import binding_utils

    p.require(binding_utils.CUDA_VISIBLE_DEVICES == UUID and binding_utils.MUJOCO_EGL_DEVICE_ID == '1'
              and binding_utils.GLContext.__module__ == 'robosuite.renderers.context.egl_context',
              'actual robosuite binding route differs')
    return dict(environment=ENV, egl=egl_identity(1), gl_context=binding_utils.GLContext.__module__,
                original_payload_reads=0, native_steps=0)


def definition():
    cfg, parent = original._definition('eval')
    audit_pin = original.pin(train_audit.BINDING)
    audit_record = json.loads(Path(parent['lineage']['training_audit']['path']).read_text())
    p.require(audit_record['audit_binding'] == audit_pin and audit_record['audit_version'] == 2,
              'versioned independent training audit lineage')
    p.require(cfg['runtime']['physical_gpu'] == 0 and cfg['runtime']['GPU_UUID'] == UUID
              and cfg['runtime']['MUJOCO_EGL_DEVICE_ID'] == '0'
              and cfg['runtime']['CUDA_VISIBLE_DEVICES'] == '0', 'parent hardware differs')
    cfg['runtime'].update(ENV)
    proof = json.loads(IMPORT_PROOF.read_text())
    p.require(proof['environment'] == ENV and proof['egl']['GPU_UUID'] == UUID
              and proof['egl']['device_index'] == 1
              and proof['gl_context'] == 'robosuite.renderers.context.egl_context'
              and proof['original_payload_reads'] == proof['native_steps'] == 0, 'real import proof differs')
    value = dict(**parent, version=2, runtime=cfg['runtime'], import_proof=original.pin(IMPORT_PROOF),
                 training_audit_binding=audit_pin,
                 authorization='2026-12-03 user approved EGL 1 for bound physical GPU0',
                 hardware_change='select same physical CUDA card by UUID for robosuite import; render on EGL1',
                 revised_dependencies=dependency_pins(WHITELIST, phase='eval_gpu_uuid_v2'))
    return cfg, value


def validate(binding, phase):
    p.require(Path(binding).resolve() == BINDING and phase == 'eval', 'fixed EGL1 evaluation binding')
    cfg, value = definition()
    p.require(json.loads(BINDING.read_text()) == value, 'EGL1 execution binding drift')
    return cfg, value


def hardware():
    rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory',
        '--format=csv,noheader,nounits'], text=True)
    row = next([x.strip() for x in line.split(',')] for line in rows.splitlines() if line.split(',')[0].strip() == '0')
    p.require(row[1] == UUID and int(row[3]) <= 512 and int(row[4]) <= 5
              and UUID not in processes, 'physical GPU0 is occupied or UUID changed')
    return dict(target_gpu=row, gpu_rows_before_run=rows, compute_processes_before_run=processes)


def runtime(cfg):
    result = hardware()
    proof = import_check()
    p.require(all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
              and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'bound deterministic environment')
    p.require(sys.version.split()[0] == '3.10.22' and os.path.ismount('/data')
              and os.access(p.ROOT/'results', os.W_OK), 'bound Python or persistent storage differs')
    for pkg, version in cfg['versions'].items():
        p.require(importlib.metadata.version(pkg) == version, 'runtime package drift: '+pkg)
    p.require(torch.cuda.is_available() and torch.cuda.device_count() == 1
              and torch.cuda._get_nvml_device_index(0) == 0, 'UUID must select only physical GPU0')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device('cuda:0'), dict(**result, **proof, logical_cuda_nvml_index=0)


def call_bound_worker(fn):
    api = SimpleNamespace(validate=validate, pin=original.pin)
    patched = {**fn.__globals__, 'freeze': api}
    if fn is primary.main:
        previous = SimpleNamespace(**{**vars(train.previous), 'runtime': runtime})
        patched['train'] = SimpleNamespace(**{**vars(train), 'previous': previous})
    worker = FunctionType(fn.__code__, patched, fn.__name__)
    with patch.object(sys, 'argv', [sys.argv[0], '--binding', str(BINDING)]):
        worker()


def execute():
    cfg, _ = validate(BINDING, 'eval')
    train.check_deadline()
    hardware()
    p.require(egl_identity(1)['GPU_UUID'] == UUID and not Path(cfg['output']).exists(),
              'EGL UUID and exclusive new evaluation output required')
    log = original.VALIDATION/'eval-egl1-real'
    log.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, **ENV, 'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1',
           'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
    records = []
    try:
        for stage, seconds in [('primary', 4800), ('audit', 1800)]:
            child_env = {**env, 'CUDA_VISIBLE_DEVICES': ''} if stage == 'audit' else env
            records.append(launch([sys.executable, '-m', __spec__.name, stage],
                console=log/(stage+'.log'), environment=child_env, seconds=seconds,
                rss_limit=cfg['runtime']['RSS_limit_bytes']))
    except BaseException as error:
        train.previous.durable_json(log/'stopped.json', dict(error=repr(error), processes=records, automatic_retry=False))
        raise
    completion = Path(cfg['output'])/'eval/completion.json'
    train.previous.durable_json(log/'pipeline.json', dict(processes=records, completion=original.pin(completion)))
    return json.loads(completion.read_text())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('import-check', 'prepare', 'execute', 'primary', 'audit'))
    args = parser.parse_args()
    if args.stage == 'import-check':
        train.previous.durable_json(IMPORT_PROOF, import_check())
        print(IMPORT_PROOF)
    elif args.stage == 'prepare':
        cfg, binding = definition()
        p.require(not Path(cfg['output']).exists(), 'evaluation namespace already claimed')
        train.previous.durable_json(BINDING, binding)
        validate(BINDING, 'eval')
        print(BINDING)
    elif args.stage == 'execute':
        print(json.dumps(execute()), flush=True)
    else:
        call_bound_worker(primary.main if args.stage == 'primary' else audit.main)
