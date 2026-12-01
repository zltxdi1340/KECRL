"""Prepare bound84-archive public review, then execute CPU primary and audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_context_free_failure_review as e
from experiments.execute_libero_v3_source_abc import launch


def prepare(paths):
    e.require(not e.BINDING.exists() and not e.CONFIG.exists(),'new readonly version required')
    for path in paths:e.require(Path(path).resolve().parent==e.LOG and Path(path).suffix in ['.json','.xml','.log'],'phase validation metadata only')
    validation=[e.pin(p) for p in paths];v=next((r for r in validation if Path(r['path']).name=='verification.json'),None)
    e.require(v is not None,'machine synthetic proof required');proof=json.loads(Path(v['path']).read_text())
    e.require(proof['status']=='passed_synthetic28_public_numeric_keyframe_review'
        and proof['original_research_payload_reads']==proof['original_research_payload_SHA']==proof['native_steps']==proof['model_forwards']==0
        and proof['environment_passed'],'zero-research synthetic proof')
    e.require({r['path'] for r in proof['tested_code']}=={str(e.ROOT/n) for n in e.CODE+[e.TEST,e.DOC]},'complete tested code closure')
    e.require(all(e.pin(r['path'])==r for r in proof['tested_code']),'code changed after tests')
    item=proof['human_audit'];e.require(Path(item['path']).resolve()==e.LOG/'human/audit.json' and e.pin(item['path'])==item,'durable human audit')
    audit=json.loads(Path(item['path']).read_text());e.require(audit['status']=='passed_independent_readonly28_scalar_and_keyframe_audit'
        and audit['groups']==28 and audit['archives']==84 and audit['pid']!=audit['primary_pid'],'full28 fresh CPU audit required')
    cfg,parent=e.metadata();e.require(not Path(cfg['output']).exists(),'fresh review output')
    e.durable_json(e.CONFIG,cfg);deps={r['path']:r for r in parent['code_dependencies']}
    extra=e.ROOT/'experiments/analyze_libero_task7_v2_v3_crosscheck.py'
    for path in [e.ROOT/n for n in e.CODE+[e.TEST,e.DOC]]+[e.CONFIG,e.parent.BINDING,extra]:
        item=e.pin(path);e.require(item['path'] not in deps or deps[item['path']]==item,'immutable parent conflict');deps[item['path']]=item
    e.durable_json(e.BINDING,dict(status='bound_before_28_review_archive_reads',config=e.pin(e.CONFIG),code_dependencies=[deps[k] for k in sorted(deps)],
        validation=validation,original_payload_reads_before_binding=0,original_payload_SHA_before_binding=0,
        authority='User continued the all28 paired failures readonly review: public commands/states and fixed keyframes; zero training/model/env/private truth'))
    e.preflight();return e.BINDING


def execute(binding,log):
    cfg,_=e.preflight(binding);e.require(not Path(cfg['output']).exists(),'no automatic readonly replay')
    log=Path(log);log.mkdir(parents=True,exist_ok=False)
    env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}
    records=[]
    try:
        for name in ['analyze_libero_v3_context_free_failures','audit_libero_v3_context_free_failures']:
            records.append(launch([sys.executable,'-m','experiments.'+name,'--binding',str(binding)],console=log/(name+'.log'),
                environment=env,seconds=900,rss_limit=8*1024**3))
        result=dict(status='complete_readonly28_primary_and_independent_CPU_audit',processes=records,
            completion=e.pin(Path(cfg['output'])/'completion.json'),native_steps=0,model_forwards=0)
        e.durable_json(log/'pipeline.json',result);return result
    except BaseException as error:
        e.durable_json(log/'stopped.json',dict(status='stopped_no_retry',error=repr(error),processes=records));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser();choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--prepare-binding',action='store_true');choice.add_argument('--run-stage',action='store_true')
    parser.add_argument('--validation',type=Path);parser.add_argument('--binding',type=Path);parser.add_argument('--log',type=Path);args=parser.parse_args()
    if args.prepare_binding:
        e.require(args.validation is not None and args.binding is None and args.log is None,'preparation only args')
        item=prepare(json.loads(args.validation.read_text()))
        print(json.dumps(dict(status='bound_before_numeric_and_RGB_payload',binding=e.pin(item))))
    else:
        e.require(args.validation is None and args.binding is not None and args.log is not None,'explicit bound execution')
        print(json.dumps(execute(args.binding,args.log)))
