"""Prepare training binding without payload reads; real launch is explicit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_outer200_execution_v2 as e
from experiments.execute_libero_v3_source_abc import launch


def validation_pins(paths):
    for path in paths:
        e.require(Path(path).resolve().parent==e.LOG and Path(path).name in e.VALIDATION_NAMES,
            'only this phase metadata may be hashed as validation')
    return [e.pin(path) for path in paths]


def synthetic_audit(item):
    e.require(Path(item['path']).resolve()==e.VERIFIED_HUMAN_AUDIT,
        'durable current-phase human audit required; pytest temporary evidence cannot bind research execution')
    e.require(e.pin(item['path'])==item,'human audit changed')
    return json.loads(Path(item['path']).read_text())


def prepare(validation):
    if e.BINDING.exists():e.preflight(e.BINDING);return e.BINDING
    cfg,science=e.science.validate_freeze()
    e.require(not Path(cfg['output']).exists() and not Path(cfg['checkpoints']).exists(),'new real training namespace')
    e.require(validation_pins([x['path'] for x in validation])==validation,'validation files changed')
    proof=next((x for x in validation if Path(x['path']).name=='verification.json'),None)
    e.require(proof is not None,'machine synthetic proof required')
    value=json.loads(Path(proof['path']).read_text())
    e.require(value['status']=='passed_outer200_full_synthetic_training_and_fresh_audit'
        and value['original_research_payload_reads']==value['original_research_payload_SHA']==value['real_training_updates']==value['real_native_steps']==0
        and value['environment_passed'],'zero-research complete synthetic validation required')
    e.require({x['path'] for x in value['tested_code']}=={str(e.ROOT/n) for n in e.CODE+[e.TEST,e.DOC]},
        'all new execution code/test/contract must be covered by validation')
    e.require(all(e.pin(x['path'])==x for x in value['tested_code']),'code changed after validation')
    e.verify_synthetic_metadata(value)
    human=synthetic_audit(value['human_audit'])
    e.require(human['status']==e.AUDIT_STATUS and human['identity_initializations_verified']==18
        and human['source_checkpoint_count']==12 and human['target_checkpoint_count']==18
        and human['actual_operations']['source_outer']==2400 and human['actual_operations']['identity_pullbacks']==9600
        and human['actual_operations']['target_updates']==9000 and human['probe_query_reads']==0
        and human['pid']!=human['primary_pid'] and human['simulated_episode_count']==360
        and human['decision']['passed'] is False and human['decision']['historical_results_pooled'] is False,
        'full human source2400/target9000 plus30 checkpoint audit required')
    e.require(all(human['actual_operations'][key]==value for key,value in dict(source_data_gradients=19200,
        source_inner=4800,telemetry_tasks=9600,telemetry_updates=2400,telemetry_norms=19200,
        telemetry_support_clips=4800,telemetry_outer_clips=2400).items()), 'complete actual outer200 telemetry counters')
    e.durable_json(e.CONTRACT,e.contract(cfg));e.durable_json(e.AUTH,e.authority(cfg))
    deps={x['path']:x for x in science['dependencies']}
    for path in [e.ROOT/n for n in e.CODE+[e.TEST,e.DOC]+e.SYNTHETIC_LINEAGE_CODE]+[e.science.FREEZE,e.CONTRACT,e.AUTH]:
        item=e.pin(path);e.require(item['path'] not in deps or deps[item['path']]==item,'science dependency conflict');deps[item['path']]=item
    e.durable_json(e.BINDING,dict(status='bound_outer200_training_before_payload',science=e.pin(e.science.CONFIG),
        scientific_freeze=e.pin(e.science.FREEZE),contract=e.pin(e.CONTRACT),authorization=e.pin(e.AUTH),
        code_dependencies=[deps[k] for k in sorted(deps)],validation=validation,declared_inputs=e.declared_inputs(cfg),
        payload_reads_before_binding=0,payload_SHA_before_binding=0,real_training_started=False,physical_steps=0))
    e.preflight(e.BINDING);return e.BINDING


def execute(binding,log):
    cfg,_=e.preflight(binding);log=Path(log);log.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'0','MUJOCO_EGL_DEVICE_ID':'0','MUJOCO_GL':'egl',
        'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}
    records=[]
    try:
        for module,cpu in [('run_libero_v3_outer200_v2',False),('audit_libero_v3_outer200_v2',True)]:
            environment={**env,'CUDA_VISIBLE_DEVICES':''} if cpu else env
            records.append(launch([sys.executable,'-m','experiments.'+module,'--binding',str(binding)],console=log/('audit.log' if cpu else 'primary.log'),
                environment=environment,seconds=1800 if cpu else cfg['runtime']['training_and_cache_wall_seconds_max'],rss_limit=cfg['runtime']['RSS_limit_bytes']))
        value=dict(status='complete_outer200_training_and_independent_audit',processes=records,
            completion=e.pin(Path(cfg['output'])/'train/completion.json'),physical_steps=0,validation_unlocked=False,heldout_unlocked=False)
        e.durable_json(log/'pipeline.json',value);return value
    except BaseException as error:
        e.durable_json(log/'stopped.json',dict(status='stopped_no_retry',error=repr(error),processes=records));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--prepare-binding',action='store_true');choice.add_argument('--run-stage',action='store_true')
    parser.add_argument('--validation',type=Path);parser.add_argument('--binding',type=Path);parser.add_argument('--log',type=Path)
    args=parser.parse_args()
    if args.prepare_binding:
        e.require(args.validation is not None and args.binding is None and args.log is None,'preparation only inputs')
        paths=json.loads(args.validation.read_text())
        print(json.dumps(dict(status='prepared_outer200_training_binding_no_research_payload',binding=e.pin(prepare(validation_pins(paths))))))
    else:
        e.require(args.binding is not None and args.log is not None and args.validation is None,'explicit future bound launch')
        print(json.dumps(execute(args.binding,args.log)))
