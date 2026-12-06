"""Prepare explicit train binding, or later launch once under the v2 watchdog."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_inner_horizon_execution as e
from experiments.libero_process_watchdog_v2 import launch


def prepare():
    if e.BINDING.exists():
        e.preflight(e.BINDING)
        return e.BINDING
    cfg,frozen=e.science.validate_freeze()
    e.require(not Path(cfg['output']).exists() and not Path(cfg['checkpoints']).exists(),
              'new exclusive research output/checkpoint namespaces required')
    validation=[e.pin(e.LOG/name) for name in ['tests.log','tests.xml','environment.log','verification.json','human-audit.json']]
    e.verify_validation(validation)
    e.durable_json(e.CONTRACT,e.contract(cfg));e.durable_json(e.AUTH,e.authority(cfg))
    deps=e.science.dependency_pins(e.science.EXEC_WHITELIST,phase='train')
    closure={item['path']:item['sha256'] for item in deps}
    e.require({x['path']:x['sha256'] for x in frozen['dependencies']}.items()<=closure.items(),
              'training allowlist must include complete scientific closure')
    for path in [e.CONTRACT,e.AUTH,e.science.FREEZE,e.science.WHITELIST]:
        e.require(closure.get(str(path))==e.pin(path)['sha256'],'binding metadata missing from explicit allowlist')
    e.durable_json(e.BINDING,dict(status='bound_inner_horizon_train_before_payload',
        science=e.pin(e.science.CONFIG),scientific_freeze=e.pin(e.science.FREEZE),
        whitelist=e.pin(e.science.EXEC_WHITELIST),contract=e.pin(e.CONTRACT),authorization=e.pin(e.AUTH),
        code_dependencies=deps,validation=validation,declared_inputs=e.declared_inputs(cfg),
        payload_reads_before_binding=0,payload_SHA_before_binding=0,real_training_started=False,
        physical_steps=0,automatic_retry=False,evaluation_bound=False))
    e.preflight(e.BINDING)
    return e.BINDING


def execute(binding,log):
    cfg,_=e.preflight(binding)
    # Runtime GPU/UUID admission precedes the exclusive run claim and payload IO.
    # The CLI is an explicit real-run action; preparing a binding never calls it.
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    gpu=idle_gpu(0)
    e.require(gpu['target_gpu'][1]==cfg['runtime']['GPU_UUID'],'GPU0 UUID differs; no device switch')
    log=Path(log);log.mkdir(parents=True,exist_ok=False)
    environment={**os.environ,'CUDA_VISIBLE_DEVICES':'0','MUJOCO_EGL_DEVICE_ID':'0','MUJOCO_GL':'egl',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
        'OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}
    records=[]
    try:
        for module,cpu in [('run_libero_v3_inner_horizon',False),('audit_libero_v3_inner_horizon',True)]:
            env={**environment,'CUDA_VISIBLE_DEVICES':''} if cpu else environment
            records.append(launch([sys.executable,'-m','experiments.'+module,'--binding',str(binding)],
                console=log/('audit.log' if cpu else 'primary.log'),environment=env,
                seconds=1800 if cpu else cfg['runtime']['training_and_cache_wall_seconds_max'],
                rss_limit=cfg['runtime']['RSS_limit_bytes']))
        value=dict(status=e.COMPLETE_STATUS,processes=records,
            completion=e.pin(Path(cfg['output'])/'train/completion.json'),physical_steps=0,
            validation_unlocked=False,heldout_unlocked=False,evaluation_bound=False)
        e.durable_json(log/'pipeline.json',value)
        return value
    except BaseException as error:
        e.durable_json(log/'stopped.json',dict(status='stopped_no_retry',error=repr(error),processes=records))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--freeze-science',action='store_true')
    parser.add_argument('--prepare-binding',action='store_true')
    parser.add_argument('--run-stage',action='store_true')
    parser.add_argument('--binding',type=Path,default=e.BINDING)
    parser.add_argument('--log',type=Path)
    args=parser.parse_args()
    e.require(sum([args.freeze_science,args.prepare_binding,args.run_stage])==1,'select exactly one explicit stage')
    if args.freeze_science:print(json.dumps(dict(scientific_freeze=str(e.science.freeze_science()))))
    elif args.prepare_binding:print(json.dumps(dict(binding=str(prepare()))))
    else:
        e.require(args.log is not None,'exclusive durable log directory required')
        print(json.dumps(execute(args.binding,args.log)))
