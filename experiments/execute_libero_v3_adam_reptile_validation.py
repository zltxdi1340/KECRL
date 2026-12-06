"""Versioned validation preparation, once-only workers and independent audits."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import torch

from experiments import audit_libero_v3_adam_reptile_validation as train_audit
from experiments import execute_libero_v3_adam_reptile_gpu_uuid_eval_v2 as gpu0
from experiments import libero_v3_adam_reptile_validation_eval as evaluation
from experiments import libero_v3_adam_reptile_validation_protocol as p
from experiments import libero_v3_inner_horizon_evaluation as eval_base
from experiments import run_libero_v3_adam_reptile_validation as train
from experiments.libero_action_component_audit_execution import zero_update_guard
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_v3_inner_horizon_freeze import dependency_pins
from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter

PREFIX='libero-v3-adam-reptile-validation'
FROZEN=p.ROOT/f'configs/{PREFIX}-freeze_v1.json'
BINDING={stage:p.ROOT/f'configs/{PREFIX}-{stage}-binding_v1.json' for stage in ('train','eval')}
LOG=p.ROOT/'logs'/p.RUN
ENV={**gpu0.ENV,'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1',
     'OPENBLAS_NUM_THREADS':'1','PYTHONHASHSEED':'0'}


def read(path):
    return json.loads(Path(path).read_text())


def deps(stage):
    return dependency_pins(p.ROOT/f'configs/{PREFIX}-{stage}-whitelist_v1.json',phase=stage)


def verify_proofs():
    tr=read(LOG/'synthetic-train/audit.json')
    ev=read(LOG/'synthetic-eval/audit.json')
    p.require(tr['status']==train_audit.AUDIT_STATUS and tr['warm_prefix_matches']==420
              and tr['actual_operations']['source_outer']==1800 and tr['actual_operations']['source_inner']==78000
              and tr['actual_operations']['source_backward']==88200 and tr['actual_operations']['target_updates']==12000,
              'full invented training envelope and matching prefix required')
    p.require(ev['status']==evaluation.AUDIT_STATUS and ev['episodes']==480
              and ev['actual_operations']['native_steps']==146400 and not ev['decision']['passed'],
              'full invented evaluation envelope and independent gate required')
    p.require(all(x['pid']!=x['primary_pid'] and x['original_payload_reads']==x['original_payload_hashes']==0
                  for x in (tr,ev)), 'fresh audits and zero research payload')
    proof=LOG/'tests.xml'
    tree=ET.parse(proof).getroot()
    suites=[tree] if tree.tag=='testsuite' else list(tree)
    p.require(sum(int(s.get('tests',0)) for s in suites)>=5 and
              all(int(s.get(k,0))==0 for s in suites for k in ('errors','failures','skipped')), 'focused regressions passed')
    return [p.pin(LOG/name) for name in ('synthetic-train/audit.json','synthetic-eval/audit.json','tests.xml')]


def freeze():
    proofs=verify_proofs()
    dependencies=deps('science')
    train.base.durable_json(p.SCIENCE,p.make_science())
    train.base.durable_json(FROZEN,dict(science=p.pin(p.SCIENCE),dependencies=dependencies,proofs=proofs,
                   research_payload_reads=0,research_payload_hashes=0,execution_authorized=False))


def definition(stage):
    cfg=read(p.SCIENCE)
    fixed=read(FROZEN)
    p.require(cfg==p.make_science() and fixed==dict(science=p.pin(p.SCIENCE),dependencies=deps('science'),
              proofs=verify_proofs(),research_payload_reads=0,research_payload_hashes=0,
              execution_authorized=False),'science or whitelist changed')
    dependency=deps(stage)
    result=dict(stage=stage,science=p.pin(p.SCIENCE),freeze=p.pin(FROZEN),dependencies=dependency,
                no_automatic_retry=True,heldout_authorized=False,qualification_authorized=False)
    if stage=='train':
        result.update(inputs=p.declared_inputs(cfg,phase='train'),operation_caps=train.caps(cfg))
    else:
        validate('train')
        folder=Path(cfg['output'])/'train'
        process=read(folder/'process.json')
        audited=read(folder/'independent-audit.json')
        bind=p.pin(BINDING['train'])
        p.require(audited['status']==train_audit.AUDIT_STATUS and audited['profile']==train.PROFILE
                  and audited['policy_parameters']==p.POLICY_PARAMETERS
                  and audited['raw']==process['raw']==p.pin(folder/'training.json')
                  and audited['binding']==process['binding']==bind
                  and audited['process']==p.pin(folder/'process.json')
                  and audited['pid']!=process['pid'] and audited['warm_prefix_matches']==420
                  and audited['actual_operations']['source_checkpoints']==9
                  and audited['actual_operations']['target_checkpoints']==24,'independent trained lineage required')
        keys=('probe','seed','arm','checkpoint','initial_hash','frozen','updates')
        targets=[{k:row[k] for k in keys} for row in audited['targets']]
        p.require([tuple(row[k] for k in ('probe','seed','arm')) for row in targets]==train.identities('target'),
                  'exact trained checkpoint roster')
        cfg.update(output=str(p.ROOT/'results'/(p.RUN+'-eval')),initial_banks=p.declared_inputs(cfg,phase='eval'),
                   native_steps_max=146400)
        result.update(training_binding=bind,audit=p.pin(folder/'independent-audit.json'),
            initial_banks=cfg['initial_banks'],lineage=dict(targets=targets,jobs=p.jobs()),operation_caps=eval_base.caps(cfg))
    return cfg,result


def validate(stage):
    cfg,expected=definition(stage)
    p.require(read(BINDING[stage])==expected,'execution binding drift')
    return cfg,expected


def prepare(stage):
    cfg,value=definition(stage)
    p.require(not Path(cfg['output']).exists(),'fresh result namespace required')
    train.base.durable_json(BINDING[stage],value)
    validate(stage)


def cpu():
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','fresh CPU audit requires hidden CUDA')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def hardware_claim(stage,cfg):
    p.require({k:os.environ.get(k) for k in gpu0.ENV}==gpu0.ENV,'selected GPU environment')
    device,gpu=gpu0.runtime(cfg)
    claim=dict(stage=stage,binding=p.pin(BINDING[stage]),pid=os.getpid(),no_automatic_retry=True,
               gpu=gpu,dtype=str(torch.get_default_dtype()),tf32=torch.backends.cuda.matmul.allow_tf32,
               cudnn_tf32=torch.backends.cudnn.allow_tf32,
               deterministic=torch.are_deterministic_algorithms_enabled(),threads=torch.get_num_threads(),
               interop=torch.get_num_interop_threads())
    output=Path(cfg['output'])
    if stage=='train':
        p.require(not Path(cfg['checkpoints']).exists(),'exclusive output checkpoints')
    output.mkdir(parents=True,exist_ok=False)
    train.base.fsync_directory(output.parent)
    train.base.durable_json(output/(stage+'-started.json'),claim)
    return device,claim


def verify_process(stage,cfg):
    root=Path(cfg['output'])
    claim=read(root/(stage+'-started.json'))
    proc=read(root/stage/'process.json')
    raw=root/stage/('training.json' if stage=='train' else 'evaluation.json')
    p.require(claim['stage']==stage and claim['binding']==p.pin(BINDING[stage])
              and claim['no_automatic_retry'] and claim['pid']!=os.getpid()
              and all(proc[k]==v for k,v in claim.items()) and proc['raw']==p.pin(raw),
              'once-only child process lineage')
    p.require(claim['dtype']=='torch.float32' and claim['tf32'] is claim['cudnn_tf32'] is False
              and claim['deterministic'] is True and claim['threads']==claim['interop']==1
              and claim['gpu']['egl']['GPU_UUID']==claim['gpu']['target_gpu'][1]==gpu0.UUID
              and claim['gpu']['logical_cuda_nvml_index']==0, 'frozen device/dtype')
    return raw,proc


def train_primary():
    cfg,bound=validate('train')
    device,claim=hardware_claim('train',cfg)
    inputs=bound['inputs']
    gate=train.PayloadGate(cfg,inputs)
    ledger=train.BudgetLedger(cfg)
    with gate.installed():
        public=train_audit.load_public(inputs['public_weights'],gate,ledger)
        train.train_core(cfg,inputs,train.real_profile(cfg),public,gate=gate,ledger=ledger,device=device)
    folder=Path(cfg['output'])/'train'
    train.base.durable_json(folder/'process.json',dict(**claim,raw=p.pin(folder/'training.json')))


def train_independent():
    cpu()
    cfg,bound=validate('train')
    path,proc=verify_process('train',cfg)
    inputs=bound['inputs']
    gate=train.PayloadGate(cfg,inputs,audit=True)
    with gate.installed(),torch.no_grad(),zero_update_guard():
        public=train_audit.load_public(inputs['public_weights'],gate)
        report=train_audit.audit_training(cfg,read(path),train.real_profile(cfg),public,gate=gate,inputs=inputs)
    p.require(not gate.denials,'training audit scope')
    out=path.parent/'independent-audit.json'
    train.base.durable_json(out,dict(**report,raw=proc['raw'],binding=proc['binding'],
                                     process=p.pin(path.parent/'process.json'),pid=os.getpid()))
    print(json.dumps({k:v for k,v in report.items() if k!='targets'}),flush=True)


def eval_primary():
    cfg,bound=validate('eval')
    device,claim=hardware_claim('eval',cfg)
    lineage=bound['lineage']
    gate=evaluation.PayloadGate(cfg,lineage)

    def adapter(task,states):
        p.require(task in p.TASKS,'only validation native task')
        return _build_injected_adapter(suite_name='libero_spatial',task_id=task,
            seed=20261022,image_size=128,max_episode_steps=300,stabilization_steps=5,initial_states=states)

    with gate.installed():
        evaluation.run_core(cfg,lineage,train.real_profile(cfg),gate=gate,ledger=eval_base.BudgetLedger(cfg),
            device=device,initial_loader=lambda task:evaluation.load_bank(cfg,gate,task),adapter_factory=adapter)
    path=Path(cfg['output'])/'eval'
    train.base.durable_json(path/'process.json',dict(**claim,raw=p.pin(path/'evaluation.json')))


def eval_independent():
    cpu()
    cfg,bound=validate('eval')
    path,proc=verify_process('eval',cfg)
    raw=read(path)
    journal=[json.loads(line) for line in (path.parent/'episodes.jsonl').read_text().splitlines()]
    progress=read(path.parent/'progress.json')
    p.require(journal==raw['rows'] and progress['completed_episodes']==480 and progress['pending_episode'] is None
              and progress['reserved_in_flight_native_steps']==0
              and progress['completed_ledger']['counts']==raw['ledger']['counts'],'fsynced rollout journal/ledger')
    gate=evaluation.PayloadGate(cfg,bound['lineage'],audit=True)
    with gate.installed(),torch.no_grad(),zero_update_guard():
        report=evaluation.audit_core(cfg,bound['lineage'],raw,gate=gate,expected_profile=train.PROFILE)
    p.require(not gate.denials,'closed-loop audit scope')
    out=path.parent/'independent-audit.json'
    train.base.durable_json(out,dict(**report,raw=proc['raw'],binding=proc['binding'],
                                    process=p.pin(path.parent/'process.json'),pid=os.getpid()))
    train.base.durable_json(path.parent/'completion.json',dict(
        status='complete_independently_audited_adam_reptile_validation_480',audit=p.pin(out),
        decision=report['decision'],heldout_authorized=False,qualification_authorized=False))
    print(json.dumps(dict(checks=report['checks'],decision=report['decision'])),flush=True)


def execute(stage):
    cfg,_=validate(stage)
    gpu0.hardware()
    p.require(not Path(cfg['output']).exists(),'output namespace already claimed')
    log=LOG/(stage+'-real')
    log.mkdir(exist_ok=False)
    environment={**os.environ,**ENV}
    records=[]
    def worker(action,seconds,is_cpu):
        env={**environment,'CUDA_VISIBLE_DEVICES':''} if is_cpu else environment
        return launch([sys.executable,'-m','experiments.execute_libero_v3_adam_reptile_validation',action],
            console=log/(action+'.log'),environment=env,seconds=seconds,
            rss_limit=cfg['runtime']['RSS_limit_bytes'])
    try:
        cap=cfg['runtime']['training_and_cache_wall_seconds_max' if stage=='train' else 'closed_loop_wall_seconds_max']
        records.append(worker(stage+'-primary',cap,False))
        records.append(worker(stage+'-audit',1800,True))
    except BaseException as error:
        train.base.durable_json(log/'stopped.json',dict(error=repr(error),processes=records,no_automatic_retry=True))
        raise
    report=Path(cfg['output'])/stage/'independent-audit.json'
    result=dict(status='complete_independently_audited_validation_'+stage,processes=records,audit=p.pin(report))
    train.base.durable_json(log/'pipeline.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    actions={'freeze':freeze, 'prepare-train':lambda:prepare('train'), 'prepare-eval':lambda:prepare('eval'),
             'train':lambda:execute('train'), 'eval':lambda:execute('eval'), 'train-primary':train_primary,
             'train-audit':train_independent,'eval-primary':eval_primary,'eval-audit':eval_independent}
    parser.add_argument('action',choices=tuple(actions))
    actions[parser.parse_args().action]()
