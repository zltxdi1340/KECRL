"""Prepare evaluation binding, or run the explicitly authorized bound stage."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_context_free_replication_evaluation_v2 as e
from experiments.execute_libero_v3_source_abc import launch


def execute(binding,log):
    cfg,_,_=e.preflight(binding);log=Path(log);log.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','MUJOCO_EGL_DEVICE_ID':'0','MUJOCO_GL':'egl','CUBLAS_WORKSPACE_CONFIG':':4096:8',
        'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'};records=[]
    try:
        for module,cpu in [('run_libero_v3_context_free_replication_eval_v2',False),('audit_libero_v3_context_free_replication_eval_v2',True)]:
            records.append(launch([sys.executable,'-m','experiments.'+module,'--binding',str(binding)],
                console=log/('audit.log' if cpu else 'primary.log'),environment={**env,'CUDA_VISIBLE_DEVICES':''} if cpu else env,
                seconds=1800 if cpu else cfg['runtime']['closed_loop_wall_seconds_max'],rss_limit=cfg['runtime']['RSS_limit_bytes']))
        result=dict(status='complete_context_free_replication_360_and_fresh_CPU_audit',processes=records,
            completion=e.pin(Path(cfg['output'])/'eval/completion.json'),validation_unlocked=False,heldout_unlocked=False)
        e.durable_json(log/'pipeline.json',result);return result
    except BaseException as error:
        e.durable_json(log/'stopped.json',dict(status='stopped_no_retry',error=repr(error),processes=records));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--prepare-binding',action='store_true');choice.add_argument('--run-stage',action='store_true')
    parser.add_argument('--validation',type=Path);parser.add_argument('--binding',type=Path);parser.add_argument('--log',type=Path);args=parser.parse_args()
    if args.prepare_binding:
        e.require(args.validation is not None and args.binding is None and args.log is None,'metadata preparation arguments only')
        result=e.prepare(e.validation_pins(json.loads(args.validation.read_text())))
        print(json.dumps(dict(status='bound_before_research_payload',binding=e.pin(result))))
    else:
        e.require(args.binding is not None and args.log is not None and args.validation is None,'explicit bound execution arguments')
        print(json.dumps(execute(args.binding,args.log)))
