"""Bound four-arm K1/K5 source training; persistent updates, no probe query."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

import torch

from experiments import libero_v3_inner_horizon_execution as e
from experiments.run_libero_v3_source_abc import FeatureCache, batch, checkpoint_value
from experiments.libero_v3_inner_horizon_protocol import schedule
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as learning
from src.algorithms.libero_bc_fomaml_inner_horizon_v1 import make_horizon_cohort
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
from src.skills.libero_pick_place_spt_context_free_v3 import (
    build_context_free_spt, instantiate_context_free_spi, make_context_free_abc,
)
from src.skills.libero_pick_place_spt_v3 import validate_policy


def real_profile(cfg):
    e.require(cfg['seeds']==e.SEEDS and all(type(seed) is int for seed in cfg['seeds']), 'actual new seed cohort required')
    family=json.loads((e.ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    settings=json.loads((e.ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record=build_context_free_spt(family,settings)
    def factory(seed,public):
        e.check_seed(seed)
        return make_horizon_cohort(record,cfg['policy'],seed=seed,public_state=public)
    def blank(seed,public):
        e.check_seed(seed)
        return make_visual_readout_policy_v3(cfg['policy'],arm='spatial_coordinates_zero_xyz',seed=seed,public_state=public)
    return dict(name='fixed_inner_horizon_v3',policy_parameters=1499144,generator_parameters=1499144,
        factory=factory,blank_policy=blank,
        spis={t:instantiate_context_free_spi(record,family,settings,t)[0] for t in e.science.SOURCES},validate=validate_policy)


def initial_tensor_set(generators):
    hashes={arm:e.tensor_hash(generators[arm].state_dict()) for arm in e.ARMS}
    schemas={arm:[(n,str(p.dtype),list(p.shape)) for n,p in generators[arm].generator_route()] for arm in e.ARMS}
    ids=[{id(p) for _,p in generators[arm].generator_route()} for arm in e.ARMS]
    storages=[{(p.device.type,p.device.index,p.untyped_storage().data_ptr())
               for _,p in generators[arm].generator_route()} for arm in e.ARMS]
    e.require(len(set(hashes.values()))==1 and all(value==schemas[e.ARMS[0]] for value in schemas.values()),'ABC initial schema/tensors differ')
    e.require(all(not ids[i]&ids[j] for i in range(4) for j in range(i)),'ABC parameter storage aliases')
    e.require(all(not storages[i]&storages[j] for i in range(4) for j in range(i)),
              'four-arm underlying parameter storage aliases')
    return dict(hashes=hashes,schema_sha256=e.json_hash(schemas[e.ARMS[0]]),independent_storage=True)


def train_core(cfg,inputs,profile,public,*,gate,ledger,device,cache_factory=FeatureCache):
    output=Path(cfg['output'])/'train';output.mkdir(parents=True,exist_ok=False);e.fsync_directory(output.parent)
    checkpoints=Path(cfg['checkpoints']);checkpoints.mkdir(parents=True,exist_ok=False);e.fsync_directory(checkpoints.parent)
    monitor=e.ComputeMonitor(ledger,profile,output/'progress.json');monitor.target_device=device
    evidence=dict(status=e.TRAIN_STATUS,probe_query_allowed=False,profile=profile['name'],
        policy_parameters=profile['policy_parameters'],generator_parameters=profile['generator_parameters'],
        folds=[],sources=[],targets=[],initial_cohorts=[],events=[],no_automatic_retry=True)
    try:
        with monitor.installed():
            for fold in cfg['folds']:
                probe=fold['probe_task'];access=e.FoldAccess(probe,evidence['events'])
                encoder=ledger.call('cache_models',profile['blank_policy'],e.SEEDS[0],public).to(device)
                frozen=monitor.check_frozen(encoder)
                loader=cache_factory(cfg,inputs,encoder.visual_encoder,gate,ledger)
                caches={}
                def cache(task,role):
                    with gate.cache_scope(access,task,role):
                        arrays,_=loader.build(task,role);caches[(task,role)]=arrays
                for task in fold['source_update_tasks']:
                    for role in ['meta_support','meta_query']:cache(task,role)
                e.require(monitor.check_frozen(encoder)==frozen,'cache encoder changed frozen state');del encoder
                cohorts={};source_refs={}
                for seed in e.SEEDS:
                    ledger.begin('generator_instances',4);generators=profile['factory'](seed,public);ledger.finish('generator_instances',4)
                    pairing=ledger.call('initial_tensor_sets',initial_tensor_set,generators)
                    evidence['initial_cohorts'].append(dict(probe=probe,seed=seed,**pairing))
                    cohorts[seed]=generators;A_before=e.tensor_hash(generators[e.ARMS[0]].state_dict())
                    plan=schedule(seed,probe,{f'{t}:{r}':len(caches[(t,r)]['actions']) for t in fold['source_update_tasks'] for r in ['meta_support','meta_query']},source=True)
                    for arm in e.ARMS:
                        generator=generators[arm].to(device);monitor.hook_generator(generator)
                        if arm==e.ARMS[0]:continue
                        initial=e.tensor_hash(generator.state_dict());fixed=monitor.check_frozen(generator.template)
                        learner=learning.InnerHorizonLearner(generator,arm=arm,probe_task=probe)
                        original=learner.task_gradients
                        def observed(task,arm,original=original):
                            gradients,receipt=original(task,arm)
                            monitor.identity(task.spi,gradients);monitor.record_task(receipt)
                            return gradients,receipt
                        learner.task_gradients=observed;history=[]
                        for update,indices in enumerate(plan):
                            tasks=[LiberoBCMetaTask(profile['spis'][t],batch(caches[(t,'meta_support')],indices[f'{t}:meta_support'],device),
                                batch(caches[(t,'meta_query')],indices[f'{t}:meta_query'],device)) for t in fold['source_update_tasks']]
                            before=monitor.check_frozen(generator.template)
                            with monitor.scope('source',probe=probe,seed=seed,arm=arm,update=update):
                                monitor.optimizer_ids=tuple(id(p) for _,p in generator.generator_route())
                                receipt=learner.step(tasks,arm)
                                monitor.commit_telemetry(receipt)
                            e.require(monitor.check_frozen(generator.template)==before==fixed,'source frozen state changed');history.append(receipt)
                        identity=dict(probe=probe,seed=seed,arm=arm)
                        source_policy_hash=e.tensor_hash(generator.template.state_dict())
                        item=e.save_checkpoint(checkpoints/f'source-{probe}-{seed}-{arm}-last200.pt',
                            checkpoint_value(generator,learner.optimizer,identity=identity,updates=200,names=[n for n,_ in learner.route],
                                initial_hash=initial,initial_frozen=fixed),gate,ledger,'source_checkpoints')
                        source_refs[(seed,arm)]=(item,source_policy_hash)
                        evidence['sources'].append(dict(**identity,checkpoint=item,initial_hash=initial,frozen=fixed,
                            policy_initialization_hash=source_policy_hash,batch_plan=plan,batch_hash=e.json_hash(plan),
                            updates=learner.completed_updates,history=history))
                        access.source_complete(seed,arm,200)
                    e.require(e.tensor_hash(generators[e.ARMS[0]].state_dict())==A_before,'source learning changed A')
                cache(probe,'meta_support')
                for generators in cohorts.values():
                    for generator in generators.values():generator.to('cpu')
                for seed in e.SEEDS:
                    plan=schedule(seed,probe,{'support':len(caches[(probe,'meta_support')]['actions'])},source=False)
                    for arm in e.ARMS:
                        generator=cohorts[seed][arm];unchanged=e.tensor_hash(generator.state_dict())
                        source_hash=e.tensor_hash(generator.template.state_dict())
                        source_checkpoint=None if arm==e.ARMS[0] else source_refs[(seed,arm)][0]
                        if arm!=e.ARMS[0]:e.require(source_hash==source_refs[(seed,arm)][1],'source template differs before target')
                        with monitor.scope('target',probe=probe,seed=seed,arm=arm):
                            result=learning.adapt500(generator,profile['spis'][probe],lambda update:batch(caches[(probe,'meta_support')],plan[update]['support'],device))
                            initial=monitor.initial_policy_hash;fixed=monitor.initial_frozen_hash
                        e.require(initial==source_hash,'target initial full state differs from source/fixed A')
                        e.require(monitor.check_frozen(result.policy)==fixed and e.tensor_hash(generator.state_dict())==unchanged,'target changed frozen/source state')
                        identity=dict(probe=probe,seed=seed,arm=arm)
                        item=e.save_checkpoint(checkpoints/f'target-{probe}-{seed}-{arm}-last500.pt',
                            checkpoint_value(result.policy,result.optimizer,identity=identity,updates=500,
                                names=[n for n,p in result.policy.named_parameters() if p.requires_grad],initial_hash=initial,initial_frozen=fixed),gate,ledger,'target_checkpoints')
                        evidence['targets'].append(dict(**identity,checkpoint=item,initial_hash=initial,frozen=fixed,
                            initializer_device='cpu',source_checkpoint=source_checkpoint,source_policy_hash=source_hash,
                            losses=list(result.losses),batch_plan=plan,batch_hash=e.json_hash(plan),updates=result.updates))
                        access.target_complete(seed,arm,result.updates);del result
                evidence['folds'].append(dict(probe=probe,caches=loader.records,peak_cache_bytes=loader.bytes))
                del caches,loader,cohorts,generator,generators,learner,tasks
                monitor.last_policy=None;gc.collect()
                if device.type=='cuda':torch.cuda.empty_cache()
        evidence.update(ledger=ledger.snapshot(),autograd_trace=monitor.trace,payload_events=gate.events,denied_payloads=gate.denials)
        e.durable_json(output/'training.json',evidence);return evidence
    except BaseException as error:
        e.durable_json(output/'stopped.json',dict(status='stopped_no_retry',error=repr(error),ledger=ledger.snapshot(),
            events=evidence['events'],autograd_trace=monitor.trace,payload_events=gate.events));raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    cfg,_=e.preflight(args.binding);device,gpu=e.runtime(cfg);e.claim(cfg,e.pin(args.binding))
    inputs=e.declared_inputs(cfg);gate=e.PayloadGate(cfg,inputs);ledger=e.BudgetLedger(cfg)
    with gate.installed():
        item=inputs['public_weights'];e.checked_pin(gate,ledger,'public_sha',item)
        with gate.operation(item['path'],'load'):public=ledger.call('public_load',torch.load,item['path'],map_location='cpu',weights_only=True)
        result=train_core(cfg,inputs,real_profile(cfg),public,gate=gate,ledger=ledger,device=device)
    e.durable_json(Path(cfg['output'])/'train/process.json',dict(science=e.pin(e.science.CONFIG),binding=e.pin(args.binding),
        training_result=e.pin(Path(cfg['output'])/'train/training.json'),
        contract=e.pin(e.CONTRACT),pid=os.getpid(),GPU=gpu,ledger=result['ledger'],device=str(device),dtype='float32',
        deterministic=torch.are_deterministic_algorithms_enabled(),torch_threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        matmul_TF32=torch.backends.cuda.matmul.allow_tf32,cudnn_TF32=torch.backends.cudnn.allow_tf32,
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'],sources=len(result['sources']),targets=len(result['targets']))),flush=True)


if __name__=='__main__':main()
