"""Prepare once, then supervise one recovery and its fresh CPU audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_source_abc_eval_recovery as r
from experiments.execute_libero_v3_source_abc import launch


def execute(binding, log):
    cfg, _, _ = r.preflight(binding)
    log = Path(log); log.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES':'0', 'MUJOCO_EGL_DEVICE_ID':'0', 'MUJOCO_GL':'egl',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8', 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}
    records = []
    try:
        for module, cpu in [('run_libero_v3_source_abc_eval_recovery',False), ('audit_libero_v3_source_abc_eval_recovery',True)]:
            environment = {**env,'CUDA_VISIBLE_DEVICES':''} if cpu else env
            records.append(launch([sys.executable,'-m','experiments.'+module,'--binding',str(binding)],
                console=log/('audit.log' if cpu else 'primary.log'), environment=environment,
                seconds=1800 if cpu else cfg['runtime']['closed_loop_wall_seconds_max'],
                rss_limit=cfg['runtime']['RSS_limit_bytes']))
        completion = Path(cfg['output'])/'eval/completion.json'
        result = dict(status='complete261_recovery_and_independent360_audit', processes=records,
            binding=r.pin(binding), completion=r.pin(completion),
            validation_unlocked=False, heldout_unlocked=False, optimizer_updates=0)
        r.durable_json(log/'pipeline.json',result); return result
    except BaseException as error:
        r.durable_json(log/'stopped.json',dict(status='stopped_recovery_no_retry',error=repr(error),processes=records))
        raise


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare-binding',action='store_true')
    parser.add_argument('--validation',type=Path)
    parser.add_argument('--binding',type=Path)
    parser.add_argument('--log',type=Path)
    args=parser.parse_args()
    if args.prepare_binding:
        r.require(args.validation is not None and args.binding is None and args.log is None, 'prepare inputs only')
        validation=[r.pin(p) for p in json.loads(args.validation.read_text())]
        print(json.dumps(dict(status='prepared_recovery_binding_zero_payload',binding=r.pin(r.prepare(validation)))))
    else:
        r.require(args.binding is not None and args.log is not None and args.validation is None, 'bound execution inputs only')
        print(json.dumps(execute(args.binding,args.log)))


if __name__=='__main__': main()
