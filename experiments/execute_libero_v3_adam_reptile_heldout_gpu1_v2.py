"""Authorized GPU1 / EGL0 device binding for the same once-only blind test."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import FunctionType, SimpleNamespace

from experiments import execute_libero_v3_adam_reptile_heldout as original
from experiments import libero_v3_inner_horizon_gpu_uuid_evaluation_v3 as approved
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_v3_inner_horizon_freeze import dependency_pins

p, train = original.p, original.train
BINDING = {s:p.ROOT/f'configs/{p.PREFIX}-{s}-gpu1-binding_v2.json' for s in ('train','eval')}
PROOF = original.LOG/'gpu1-egl0-import.json'
GPU = approved.GPU_UUID
EGL_ENV = dict(CUDA_VISIBLE_DEVICES=GPU,MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl')
ENV = {**original.ENV,**EGL_ENV}


def import_check():
    p.require({k:os.environ.get(k) for k in EGL_ENV}==EGL_ENV,'GPU1/EGL0 environment')
    egl=approved.previous.egl_identity(0)
    from robosuite.utils import binding_utils

    p.require(egl['GPU_UUID']==GPU and binding_utils.CUDA_VISIBLE_DEVICES==GPU
        and binding_utils.MUJOCO_EGL_DEVICE_ID=='0'
        and binding_utils.GLContext.__module__=='robosuite.renderers.context.egl_context',
        'physical GPU1 / EGL0 runtime import')
    return dict(egl=egl,environment=EGL_ENV,gl_context=binding_utils.GLContext.__module__,
                native_steps=0,original_payload_reads=0)


def hardware():
    gpus=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                                  '--format=csv,noheader,nounits'],text=True)
    jobs=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                  '--format=csv,noheader,nounits'],text=True)
    row=next([x.strip() for x in r.split(',')] for r in gpus.splitlines() if r.split(',')[0].strip()=='1')
    p.require(row[1]==GPU and int(row[2])<=512 and int(row[3])<=5 and GPU not in jobs,
              'physical GPU1 is occupied or UUID differs')
    return dict(gpu=row)


def definition(stage):
    fn=original.definition
    scoped=FunctionType(fn.__code__,{**fn.__globals__,'BINDING':BINDING,'validate':validate})
    cfg,value=scoped(stage)
    proof=original.read(PROOF)
    p.require(proof['environment']==EGL_ENV and proof['egl']['GPU_UUID']==GPU
              and proof['egl']['device_index']==0 and proof['native_steps']==proof['original_payload_reads']==0,
              'bound import proof')
    cfg['runtime'].update(physical_gpu=1,GPU_UUID=GPU,**EGL_ENV)
    whitelist=p.ROOT/f'configs/{p.PREFIX}-{stage}-gpu1-whitelist_v2.json'
    value.update(version=2,authorization='user approved GPU1 / EGL0 for the same holdout',
                 parent_gpu0_train_binding=p.pin(original.BINDING['train']),runtime=cfg['runtime'],
                 revised_dependencies=dependency_pins(whitelist,phase=stage+'_gpu1'),
                 import_proof=p.pin(PROOF),same_once_only_output=cfg['output'])
    return cfg,value


def validate(stage):
    cfg,value=definition(stage)
    p.require(original.read(BINDING[stage])==value,'device binding changed')
    return cfg,value


def prepare(stage):
    cfg,value=definition(stage)
    p.require(not Path(cfg['output']).exists(),'once-only namespace already claimed')
    train.base.durable_json(BINDING[stage],value)
    validate(stage)
    print(json.dumps(p.pin(BINDING[stage])),flush=True)


def hardware_claim(stage,cfg):
    fn=original.hardware_claim
    implementation=FunctionType(fn.__code__,{**fn.__globals__,'BINDING':BINDING,
        'gpu0':SimpleNamespace(ENV=EGL_ENV,runtime=approved.runtime)})
    return implementation(stage,cfg)


def verify_process(stage,cfg):
    root=Path(cfg['output'])
    claim=original.read(root/(stage+'-started.json'))
    process=original.read(root/stage/'process.json')
    path=root/stage/('training.json' if stage=='train' else 'evaluation.json')
    p.require(claim['stage']==stage and claim['binding']==p.pin(BINDING[stage])
              and claim['no_automatic_retry'] and claim['pid']!=os.getpid()
              and all(process[k]==v for k,v in claim.items()) and process['raw']==p.pin(path),'once-only child')
    p.require(claim['dtype']=='torch.float32' and claim['tf32'] is claim['cudnn_tf32'] is False
              and claim['deterministic'] is True and claim['threads']==claim['interop']==1,'precision/thread invariants')
    approved.check_gpu_receipt(claim['gpu'])
    return path,process


def worker(name):
    mapping={'train-primary':original.train_primary,'train-audit':original.train_independent,
             'eval-primary':original.eval_primary,'eval-audit':original.eval_independent}
    target=mapping[name]
    fn=FunctionType(target.__code__,{**target.__globals__,'validate':validate,'hardware_claim':hardware_claim,
                                    'verify_process':verify_process,'BINDING':BINDING})
    fn()


def execute(stage):
    cfg,_=validate(stage)
    hardware()
    output=Path(cfg['output'])
    p.require(not output.exists() and (stage!='train' or not Path(cfg['checkpoints']).exists()),
              'once-only namespace already claimed')
    log=original.LOG/(stage+'-gpu1-real')
    log.mkdir(exist_ok=False)
    records=[]
    try:
        cap=cfg['runtime']['training_and_cache_wall_seconds_max' if stage=='train' else 'closed_loop_wall_seconds_max']
        for label,seconds in [(stage+'-primary',cap),(stage+'-audit',1800)]:
            env={**os.environ,**ENV}
            if label.endswith('-audit'):
                env['CUDA_VISIBLE_DEVICES']=''
            records.append(launch([sys.executable,'-m',__spec__.name,label],console=log/(label+'.log'),
                environment=env,seconds=seconds,rss_limit=cfg['runtime']['RSS_limit_bytes']))
    except BaseException as error:
        train.base.durable_json(log/'stopped.json',dict(error=repr(error),processes=records,no_automatic_retry=True))
        raise
    receipt=dict(status='complete_independently_audited_heldout_gpu1_'+stage,processes=records,
                 audit=p.pin(output/stage/'independent-audit.json'))
    train.base.durable_json(log/'pipeline.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    actions={'import-check':lambda:train.base.durable_json(PROOF,import_check()),'prepare-train':lambda:prepare('train'),
             'prepare-eval':lambda:prepare('eval'),'train':lambda:execute('train'),'eval':lambda:execute('eval'),
             'train-primary':lambda:worker('train-primary'),'train-audit':lambda:worker('train-audit'),
             'eval-primary':lambda:worker('eval-primary'),'eval-audit':lambda:worker('eval-audit')}
    parser.add_argument('action',choices=tuple(actions))
    actions[parser.parse_args().action]()
