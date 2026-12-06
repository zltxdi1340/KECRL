"""Bound dependency adapters; preparation never launches a second evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_inner_horizon_gpu_uuid_evaluation_v3 as e
from experiments import run_libero_v3_inner_horizon_gpu1_eval_v2 as primary
from experiments import audit_libero_v3_inner_horizon_gpu1_eval_v2 as audit
from experiments.libero_process_watchdog_v2 import launch


@contextmanager
def adapted(module,binding):
    """Inject only the sealed revision API; restore globals on every exit."""
    old,argv=module.e,sys.argv
    module.e=e;sys.argv=[argv[0],'--binding',str(binding)]
    try:yield
    finally:module.e=old;sys.argv=argv


def environment(cpu=False):
    return {**os.environ,'CUDA_VISIBLE_DEVICES':'' if cpu else e.GPU_UUID,'MUJOCO_EGL_DEVICE_ID':'0','MUJOCO_GL':'egl',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}


def execute(binding,log):
    cfg,_,_=e.preflight(binding);log=Path(log);log.mkdir(parents=True,exist_ok=False);records=[]
    try:
        for flag,cpu in [('--primary',False),('--audit',True)]:
            records.append(launch([sys.executable,'-m','experiments.execute_libero_v3_inner_horizon_gpu_uuid_eval_v3',flag,'--binding',str(binding)],
                console=log/('audit.log' if cpu else 'primary.log'),environment=environment(cpu),
                seconds=1800 if cpu else cfg['runtime']['closed_loop_wall_seconds_max'],rss_limit=cfg['runtime']['RSS_limit_bytes']))
        result=dict(status=e.COMPLETE_STATUS,processes=records,completion=e.pin(Path(cfg['output'])/'eval/completion.json'),validation_unlocked=False,heldout_unlocked=False)
        e.durable_json(log/'pipeline.json',result);return result
    except BaseException as error:
        e.durable_json(log/'stopped.json',dict(status='stopped_no_retry',error=repr(error),processes=records));raise


if __name__=='__main__':
    p=argparse.ArgumentParser();c=p.add_mutually_exclusive_group(required=True)
    for name in ['prepare-binding','run-stage','primary','audit']:c.add_argument('--'+name,action='store_true')
    p.add_argument('--validation',type=Path);p.add_argument('--binding',type=Path);p.add_argument('--log',type=Path);args=p.parse_args()
    if args.prepare_binding:
        e.require(args.validation is not None and args.binding is args.log is None,'preparation only')
        print(json.dumps(dict(binding=e.pin(e.prepare(json.loads(args.validation.read_text()))))))
    elif args.run_stage:
        e.require(args.binding is not None and args.log is not None and args.validation is None,'explicit single bound restart')
        print(json.dumps(execute(args.binding,args.log)))
    else:
        e.require(args.binding is not None and args.log is args.validation is None,'bound worker only')
        module=audit if args.audit else primary
        with adapted(module,args.binding):module.main()
