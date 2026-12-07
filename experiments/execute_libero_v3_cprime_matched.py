"""Freeze and supervise one authorized C′-Matched training and evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import torch

from experiments import audit_libero_v3_adam_reptile_validation as public
from experiments import audit_libero_v3_cprime_matched as audit
from experiments import execute_libero_v3_adam_reptile_gpu_uuid_eval_v2 as gpu0
from experiments import libero_v3_cprime_matched_protocol as p
from experiments import run_libero_v3_cprime_matched as run
from experiments.libero_formal_execution import Ledger
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_v3_inner_horizon_freeze import dependency_pins
from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter

MODULE='experiments.execute_libero_v3_cprime_matched'
ENV={**gpu0.ENV,'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
     'OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}
read=p.held.read


def proof_pins():
    tests=p.LOG/'tests.xml'
    synth=p.LOG/'synthetic.json'
    root=ET.parse(tests).getroot()
    suites=[root] if root.tag=='testsuite' else list(root)
    p.require(sum(int(s.attrib['tests']) for s in suites)>=12
              and all(not int(s.get(key,0)) for s in suites for key in ('errors','failures','skipped')),
              'focused tests must pass')
    proof=read(synth)
    train,ev=proof['train'],proof['evaluate']
    p.require(train['status']==p.TRAIN_AUDIT and ev['status']==p.EVAL_AUDIT
              and train['actual_operations']['source_outer']==6000
              and train['actual_operations']['source_backward']==60000
              and train['actual_operations']['target_updates']==7500 and len(train['prefix_matches'])==3
              and ev['episodes']==300 and ev['actual_operations']['native_steps']==91500
              and ev['archived_resets_verified']==300
              and all(r['pid']!=r['primary_pid'] and r['original_payload_reads']==r['real_native_steps']==0
                      for r in (train,ev)), 'full research-free CPU envelope')
    return [p.pin(tests),p.pin(synth)]


def frozen_definition():
    return dict(science=p.pin(p.SCIENCE),whitelist=p.pin(p.WHITELIST),
        dependencies=dependency_pins(p.WHITELIST,phase='cprime_matched'),synthetic_evidence=proof_pins(),
        original_research_payload_reads=0,original_research_payload_hashes=0)


def freeze():
    p.require(not p.OUTPUT.exists() and not p.FREEZE.exists(), 'exclusive training namespace')
    proof_pins()
    cfg=p.science()
    p.require(p.pin(p.stats.INDEX)==cfg['archive'],'pinned archive metadata')
    if p.SCIENCE.exists():
        p.require(read(p.SCIENCE)==cfg,'unbound science has changed')
    else:
        run.base.durable_json(p.SCIENCE,cfg)
    run.base.durable_json(p.FREEZE,frozen_definition())


def offsets(banks, extra):
    """Only already authorized offsets and row hashes can open a held-out bank."""
    reader=p.stats.Metadata()
    index=reader.load(dict(path=str(p.stats.INDEX),sha256=p.stats.INDEX_SHA))
    audit_ref=index['stages']['held_out']['artifact_pins']['evaluation_independent_audit']
    old=reader.load(reader.load(audit_ref)['raw'])['initial_access']
    p.require(old['numeric_rows_decoded']==list(p.held.ROWS) and old['source_path']==banks['9']['path']
              and old['container_sha256']==banks['9']['sha256'],'historical task9 selection receipt')
    decoded={'9':dict(selected_offset=old['payload_offset']+old['skipped_utf8_bytes'],
        selected_utf8_bytes=old['selected_utf8_bytes'],bank_sha256_declared=old['container_sha256'],
        selected_row_sha256=old['selected_row_sha256'])}
    if extra:
        manifest=reader.load(extra)
        p.require(manifest['status']=='trusted_preexisting_initial_row_offsets'
                  and set(manifest['tasks'])=={'5','8'},'trusted task5/task8 row offset evidence')
        decoded.update(manifest['tasks'])
    missing=set(map(str,p.held.TASKS))-set(decoded)
    p.require(not missing,'strict qualification zero-read requires trusted row20–39 offsets for task'+', task'.join(sorted(missing)))
    for task,receipt in decoded.items():
        p.require(receipt['bank_sha256_declared']==banks[task]['sha256']
                  and set(receipt['selected_row_sha256'])=={str(i) for i in p.held.ROWS}
                  and all(len(value)==64 for value in receipt['selected_row_sha256'].values()),'bound offset evidence')
    return decoded,reader.inputs


def definition(stage, offset_evidence=None):
    cfg=read(p.SCIENCE)
    p.require(cfg==p.science() and read(p.FREEZE)==frozen_definition(),'C′-Matched freeze drift')
    bound=dict(stage=stage,science=p.pin(p.SCIENCE),freeze=p.pin(p.FREEZE),no_automatic_retry=True,
               original_validation_passed=False,qualification_authorized=False)
    if stage=='train':
        bound.update(inputs=p.inputs(cfg,stage),lineage=p.training_lineage(),caps=p.train_caps())
    else:
        training_cfg,_=validate('train')
        source=Path(training_cfg['output'])/'train'
        a=read(source/'independent-audit.json')
        completion=read(source/'completion.json')
        p.require(a['status']==p.TRAIN_AUDIT and completion['audit']==p.pin(source/'independent-audit.json')
                  and a['raw']==p.pin(source/'training.json') and a['binding']==p.pin(p.BINDINGS['train'])
                  and a['process']==p.pin(source/'process.json') and a['pid']!=read(source/'process.json')['pid']
                  and len(a['prefix_matches'])==3 and a['actual_operations']['target_updates']==7500,
                  'audited C′-Matched endpoints before eval')
        banks=p.inputs(cfg,stage)
        selection,offset_meta=offsets(banks,offset_evidence)
        cfg.update(output=str(p.ROOT/'results'/(p.RUN+'-eval')),initial_banks=banks,heldout_offsets=selection)
        rows=a['targets']
        p.require([(r['probe'],r['seed'],r['arm']) for r in rows]==p.identities(),'exact 15 audited targets')
        bound.update(targets=rows,train_completion=p.pin(source/'completion.json'),initial_banks=banks,
            offsets=selection,offset_metadata=offset_meta,offset_evidence=offset_evidence,
            lineage=p.evaluation_lineage(),caps=p.eval_caps())
    return cfg,bound


def validate(stage):
    actual=read(p.BINDINGS[stage])
    cfg,bound=definition(stage,actual.get('offset_evidence'))
    p.require(actual==bound,'execution binding drift')
    return cfg,bound


def prepare(stage,offset_evidence=None):
    if offset_evidence:
        path=Path(offset_evidence).resolve()
        p.require(path.is_relative_to(p.ROOT) and path.suffix=='.json','local preexisting offset metadata only')
    proof=p.pin(offset_evidence) if offset_evidence else None
    cfg,bound=definition(stage,proof)
    p.require(not Path(cfg['output']).exists(),'new output namespace')
    run.base.durable_json(p.BINDINGS[stage],bound)
    validate(stage)
    print(json.dumps(p.pin(p.BINDINGS[stage])),flush=True)


def primary(stage):
    cfg,bound=validate(stage)
    device,gpu=gpu0.runtime(cfg)
    output=Path(cfg['output'])
    output.mkdir(exist_ok=False)
    run.base.fsync_directory(output.parent)
    claim=dict(stage=stage,binding=p.pin(p.BINDINGS[stage]),pid=os.getpid(),gpu=gpu,
        dtype=str(torch.get_default_dtype()),tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_tf32=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled(),
        threads=torch.get_num_threads(),interop=torch.get_num_interop_threads(),no_automatic_retry=True)
    run.base.durable_json(output/(stage+'-started.json'),claim)
    if stage=='train':
        gate=run.TrainGate(cfg,bound['inputs'])
        ledger=run.TrainLedger(cfg)
        with gate.installed():
            weights=public.load_public(bound['inputs']['public_weights'],gate,ledger)
            run.train_core(cfg,bound['inputs'],bound['lineage'],run.profile(cfg),weights,gate=gate,ledger=ledger,device=device)
        result=output/'train/training.json'
    else:
        gate=run.EvalGate(cfg,bound['targets'])
        ledger=Ledger(bound['caps'],seconds=3600)

        def adapter(task,states):
            p.require(task in p.TASKS,'only frozen target tasks')
            return _build_injected_adapter(suite_name='libero_spatial',task_id=task,seed=20261022,
                image_size=128,max_episode_steps=300,stabilization_steps=5,initial_states=states)

        with gate.installed():
            run.evaluate(cfg,bound['targets'],bound['lineage'],run.profile(cfg),gate=gate,ledger=ledger,
                         device=device,adapter_factory=adapter)
        result=output/'eval/evaluation.json'
    run.base.durable_json(result.with_name('process.json'),dict(**claim,raw=p.pin(result)))


def independent(stage):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','fresh independent CPU')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg,bound=validate(stage)
    output=Path(cfg['output'])
    directory=output/stage
    source=directory/('training.json' if stage=='train' else 'evaluation.json')
    proc=read(directory/'process.json')
    claim=read(output/(stage+'-started.json'))
    gpu=claim['gpu']
    p.require(proc==dict(**claim,raw=p.pin(source)) and claim['pid']!=os.getpid()
              and claim['binding']==p.pin(p.BINDINGS[stage]) and claim['stage']==stage
              and claim['dtype']=='torch.float32' and claim['deterministic'] is True
              and claim['tf32'] is claim['cudnn_tf32'] is False and claim['threads']==claim['interop']==1
              and gpu['target_gpu'][1]==gpu['egl']['GPU_UUID']==gpu0.UUID
              and gpu['logical_cuda_nvml_index']==0 and claim['no_automatic_retry'],'bound subprocess')
    raw=read(source)
    with torch.no_grad(),run.replay.original.zero_update_guard():
        if stage=='train':
            gate=run.TrainGate(cfg,bound['inputs'],audit=True)
            with gate.installed():
                weights=public.load_public(bound['inputs']['public_weights'],gate)
                report=audit.audit_train(cfg,bound['inputs'],bound['lineage'],raw,run.profile(cfg),weights,gate)
        else:
            gate=run.EvalGate(cfg,bound['targets'],audit=True)
            with gate.installed():
                report=audit.audit_eval(cfg,bound['targets'],bound['lineage'],raw,run.profile(cfg),gate)
    p.require(not gate.denials,'independent audit scope')
    path=directory/'independent-audit.json'
    run.base.durable_json(path,dict(**report,pid=os.getpid(),raw=proc['raw'],binding=claim['binding'],
                                    process=p.pin(directory/'process.json')))
    completion=dict(status=p.COMPLETE if stage=='eval' else 'complete_independently_audited_cprime_matched_train',
                    audit=p.pin(path),qualification_authorized=False,original_validation_passed=False)
    run.base.durable_json(directory/'completion.json',completion)
    print(json.dumps(completion),flush=True)


def execute(stage):
    cfg,_=validate(stage)
    gpu0.hardware()
    p.require(not Path(cfg['output']).exists(),'once-only stage namespace')
    log=p.LOG/f'{stage}-real'
    log.mkdir(exist_ok=False)
    records=[]
    try:
        for action,seconds in (('primary',3600),('independent',1800)):
            env={**os.environ,**ENV}
            if action=='independent':
                env['CUDA_VISIBLE_DEVICES']=''
            records.append(launch([sys.executable,'-m',MODULE,action,stage],console=log/(action+'.log'),
                                  environment=env,seconds=seconds,rss_limit=cfg['runtime']['RSS_limit_bytes']))
    except BaseException as error:
        run.base.durable_json(log/'stopped.json',dict(error=repr(error),processes=records,no_automatic_retry=True))
        raise
    run.base.durable_json(log/'pipeline.json',dict(processes=records,
        completion=p.pin(Path(cfg['output'])/stage/'completion.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('freeze','prepare','execute','primary','independent'))
    parser.add_argument('stage',nargs='?',choices=('train','eval'))
    parser.add_argument('--heldout-offsets',type=Path)
    args=parser.parse_args()
    if args.action=='freeze':
        p.require(args.stage is None and args.heldout_offsets is None,'freeze takes no stage')
        freeze()
    elif args.action=='prepare':
        p.require(args.stage is not None and (args.heldout_offsets is None or args.stage=='eval'),'binding stage')
        prepare(args.stage,args.heldout_offsets)
    else:
        p.require(args.stage is not None and args.heldout_offsets is None,'fixed binding stage')
        {'execute':execute,'primary':primary,'independent':independent}[args.action](args.stage)
