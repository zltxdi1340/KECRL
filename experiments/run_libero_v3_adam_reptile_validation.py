"""Five-source training followed by authorized task2/6 adaptation."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path

import torch

from experiments import libero_v3_adam_reptile_validation_algorithm as alg
from experiments import libero_v3_adam_reptile_validation_protocol as p
from experiments import libero_v3_adam_reptile_execution as source_access
from experiments import run_libero_v3_adam_reptile as source
from experiments.run_libero_v3_adam_reptile import prefix_signature, check_initial
from experiments.run_libero_v3_source_abc import FeatureCache as SourceCache, batch, checkpoint_value
from experiments.libero_v3_context_free_abc_execution import save_checkpoint, tensor_hash, frozen_hash
from experiments.libero_formal_execution import Ledger
from src.algorithms.libero_bc_fomaml import LiberoBCMetaTask
from src.algorithms.libero_bc_adam_reptile_v1 import adam_step

base = source_access.previous
PROFILE = 'fixed_v3_adam_reptile_validation'
TRAIN_STATUS = 'complete_adam_reptile_validation_training'


def caps(cfg):
    b = p.budget()
    return {**{k:b[k] for k in ('source_outer','source_bc_outer','source_reptile_outer',
        'source_inner','source_backward','source_forward','target_updates','target_forward',
        'target_backward','spatial_readout','source_checkpoints','target_checkpoints')},
        'window_cache':12,'source_sha':5,'cache_encoder':12*2*128,'cache_image_rows':12*1024*20,
        'dataset_items':12*1024,'hdf5_slices':12*1024*5,'hdf5_opens':24,'public_sha':1,'public_load':1,
        'initial_reads':0,'native_steps':0,'sealed_role_reads':0,'generator_vjp':0}


class BudgetLedger(source_access.BudgetLedger):
    def __init__(self, cfg):
        self.cfg = cfg
        Ledger.__init__(self,caps(cfg),seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


def identities(kind):
    if kind=='source':
        return [(s,a) for s in p.SEEDS for a in p.ARMS[1:]]
    return [(t,s,a) for t in p.TASKS for s in p.SEEDS for a in p.ARMS]


def checkpoint_path(cfg,kind,ident):
    return Path(cfg['checkpoints'])/('-'.join([kind,*map(str,ident),f'last{200 if kind=="source" else 500}'])+'.pt')


class Admission:
    def __init__(self, cfg):
        self.cfg, self.events = cfg,[]
        self.cache_roles, self.source_done = set(),set()

    def admit(self,task,role):
        allowed = (type(task) is int and ((task in p.SOURCES and role in p.ROLES)
                   or (task in p.TASKS and role=='meta_support'
                       and self.source_done==set(identities('source')))))
        if not allowed or (task,role) in self.cache_roles:
            raise PermissionError('sealed data role or incomplete nine-source barrier')
        self.cache_roles.add((task,role))
        self.events.append(dict(event='cache',task=task,role=role))

    def complete_source(self,ident,item):
        p.require(ident in identities('source') and ident not in self.source_done
                  and item['path']==str(checkpoint_path(self.cfg,'source',ident).resolve())
                  and len(item['sha256'])==64, 'source checkpoint barrier receipt')
        self.source_done.add(ident)
        self.events.append(dict(event='source_fsynced',seed=ident[0],arm=ident[1],checkpoint=item))


class PayloadGate(source_access.base.PayloadGate):
    def __init__(self,cfg,inputs,*,audit=False):
        source_access.base.legacy.PayloadGate.__init__(self)
        self.audit,self.cache=audit,None
        p.require(set(inputs['sources'])=={str(t) for t in (*p.SOURCES,*p.TASKS)},'dataset scope')
        self.sources={str(Path(x['path']).resolve()):int(t) for t,x in inputs['sources'].items()}
        self.allowed={str(Path(inputs['public_weights']['path']).resolve()):{'hash','load'}}
        for kind in ('source','target'):
            for ident in identities(kind):
                self.allowed[str(checkpoint_path(cfg,kind,ident).resolve())]={'hash','load'} if audit else {'write','hash'}

    @contextmanager
    def cache_scope(self,access,task,role):
        p.require(not self.audit and self.cache is None,'one admitted cache scope')
        access.admit(task,role)
        self.cache=(task,role,None)
        self.events.append(dict(operation='cache_scope',task=task,role=role))
        try:
            yield
        finally:
            self.cache=None

    def operation(self,path,kind):
        if self.sources.get(str(Path(path).resolve())) in p.TASKS and kind=='hash':
            raise PermissionError('validation support does not permit a whole-file hash')
        return super().operation(path,kind)


class FeatureCache(SourceCache):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.split=deepcopy(self.split)
        support=self.split['demonstration_indices_by_task_role']['spt_validation_spi']['adaptation_support']
        p.require(support==list(range(30)),'frozen task2/6 support rows')
        # Align the cache name to the existing guarded support handler. The
        # authorized window indices and original task roles are preserved.
        self.split['demonstration_indices_by_task_role']['spt_validation_spi']={'meta_support':support}
        self.verified.update(p.TASKS)


def real_profile(cfg):
    import json
    from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
    from src.skills.libero_pick_place_spt_context_free_v3 import build_context_free_spt, make_context_free_abc
    family=json.loads((p.ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    settings=json.loads((p.ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    record=build_context_free_spt(family,settings)
    old=source.real_profile(cfg)

    def blank(seed,public):
        p.require(seed in p.SEEDS,'new validation seed required')
        return make_visual_readout_policy_v3(cfg['policy'],arm='spatial_coordinates_zero_xyz',
                                             seed=seed,public_state=public)

    def factory(seed,public):
        p.require(seed in p.SEEDS,'new validation seed required')
        cohort=make_context_free_abc(record,cfg['policy'],seed=seed,public_state=public)
        return {p.A:cohort[p.A],p.C:cohort[p.C],p.R:cohort[p.C].clone_candidate(),p.W:cohort[p.C].clone_candidate()}

    return {**old,'name':PROFILE,'blank_policy':blank,'factory':factory}


def train_core(cfg,inputs,profile,public,*,gate,ledger,device,cache_factory=FeatureCache):
    output=Path(cfg['output'])/'train'
    output.mkdir(parents=True,exist_ok=False)
    Path(cfg['checkpoints']).mkdir(parents=True,exist_ok=False)
    base.fsync_directory(output.parent)
    base.fsync_directory(Path(cfg['checkpoints']).parent)
    access=Admission(cfg)
    state=dict(status=TRAIN_STATUS,profile=profile['name'],policy_parameters=profile['policy_parameters'],
               events=access.events,sources=[],targets=[],cohorts=[],automatic_retry=False)
    try:
        with source_access.observed_training(ledger) as mode:
            encoder=profile['blank_policy'](p.SEEDS[0],public).to(device)
            frozen=frozen_hash(encoder)
            loader=cache_factory(cfg,inputs,encoder.visual_encoder,gate,ledger)

            def load(task,role):
                with gate.cache_scope(access,task,role):
                    arrays,_=loader.build(task,role)
                return {k:v.to(device) for k,v in arrays.items()}

            caches={(t,r):load(t,r) for t in p.SOURCES for r in p.ROLES}
            unions={t:{k:torch.cat((v,caches[t,'meta_query'][k]))
                    for k,v in caches[t,'meta_support'].items()} for t in p.SOURCES}
            sizes={f'{t}:{r}':len(v['actions']) for (t,r),v in caches.items()}
            cohorts,sources={},{}
            mode['phase']='source'
            for seed in p.SEEDS:
                cohort=profile['factory'](seed,public)
                cohorts[seed]=cohort
                check_initial(cohort,profile,frozen)
                common=tensor_hash(cohort[p.A].template.state_dict())
                state['cohorts'].append(dict(seed=seed,initial_hash=common))
                bc_plan=p.schedule(seed,sizes)
                reptile_plan=p.schedule(seed,sizes,reptile=True)
                prefix=[]
                for arm in p.ARMS[1:]:
                    candidate=cohort[arm].to(device)
                    learner=alg.FiveTaskBC(candidate) if arm in (p.C,p.W) else None
                    journal=output/f'source-{seed}-{arm}.jsonl'
                    for i in range(p.OUTER):
                        bc=arm==p.C or (arm==p.W and i<p.PREFIX)
                        ids=(bc_plan if bc else reptile_plan)[i]
                        signature=None
                        if bc:
                            tasks=[LiberoBCMetaTask(profile['spis'][t],
                                   batch(caches[t,'meta_support'],ids[f'{t}:meta_support'],device),
                                   batch(caches[t,'meta_query'],ids[f'{t}:meta_query'],device)) for t in p.SOURCES]
                            stats=ledger.call('source_outer',ledger.call,'source_bc_outer',learner.step,tasks,p.C)
                            if i<p.PREFIX:
                                signature=prefix_signature(candidate,learner.optimizer)
                                if arm==p.C:
                                    prefix.append(signature)
                                else:
                                    p.require(signature==prefix[i],'warm BC prefix bytes differ')
                        else:
                            def minibatch(spi,index):
                                t=spi.parameter_binding['task_id']
                                return batch(unions[t],ids[str(t)][index],device)
                            stats=alg.reptile_step(candidate,[profile['spis'][t] for t in p.SOURCES],
                                minibatch,learn=lambda f:f(),inner_step=lambda f:ledger.call('source_inner',f),
                                update=lambda f:ledger.call('source_outer',ledger.call,'source_reptile_outer',f))
                        base.append_journal(journal,dict(update=i+1,phase='bc' if bc else 'reptile',
                            batch_sha256=base.json_hash(ids),prefix_signature=signature,telemetry=stats))
                    candidate.to('cpu')
                    model=candidate.template
                    p.require(frozen_hash(model)==frozen,'source frozen backbone changed')
                    identity=dict(seed=seed,arm=arm)
                    cp=dict(identity=identity,updates=200,state_dict=model.state_dict(),initial_hash=common,
                            initial_frozen=frozen,final_hash=tensor_hash(model.state_dict()),
                            parameter_names=[n for n,_ in profile['validate'](model)],
                            optimizer=base.cpu_copy(learner.optimizer.state_dict()) if arm==p.C else None)
                    item=save_checkpoint(checkpoint_path(cfg,'source',(seed,arm)),cp,gate,ledger,'source_checkpoints')
                    row=dict(**identity,checkpoint=item,journal=base.pin(journal),final_hash=cp['final_hash'])
                    sources[seed,arm]=row
                    state['sources'].append(row)
                    access.complete_source((seed,arm),item)
                    del cp,candidate,learner,model
            del caches,unions
            p.require(frozen_hash(encoder)==frozen,'feature encoder changed')
            mode['phase']='target'
            for task in p.TASKS:
                data=load(task,'meta_support')
                for seed,cohort in cohorts.items():
                    plan=p.schedule(seed,{'support':len(data['actions'])},task=task)
                    for arm,generator in cohort.items():
                        # Context-free route: exact CPU copy of the same source
                        # ancestor for both validation tasks.
                        policy=deepcopy(generator.template)
                        before=tensor_hash(policy.state_dict())
                        ancestor=sources.get((seed,arm))
                        p.require(before==(ancestor['final_hash'] if ancestor else tensor_hash(generator.template.state_dict()))
                                  and frozen_hash(policy)==frozen,'target initialization differs')
                        policy.to(device).train()
                        route=profile['validate'](policy)
                        optimizer=torch.optim.Adam([v for _,v in route],**p.ADAM)
                        losses=[ledger.call('target_updates',adam_step,policy,route,optimizer,
                            batch(data,indices['support'],device),learn=lambda f:f()) for indices in plan]
                        identity=dict(probe=task,seed=seed,arm=arm)
                        p.require(frozen_hash(policy)==frozen and tensor_hash(generator.template.state_dict())==before,
                                  'target altered frozen weights or shared prior')
                        cp=checkpoint_value(policy,optimizer,identity=identity,updates=500,
                                            names=[n for n,_ in route],initial_hash=before,initial_frozen=frozen)
                        item=save_checkpoint(checkpoint_path(cfg,'target',(task,seed,arm)),cp,gate,ledger,'target_checkpoints')
                        state['targets'].append(dict(**identity,checkpoint=item,initial_hash=before,frozen=frozen,
                             updates=500,losses=losses,batch_hash=base.json_hash(plan),
                             source_checkpoint=ancestor['checkpoint'] if ancestor else None))
                        del cp,policy,optimizer,route
                del data
            p.require(frozen_hash(encoder)==frozen,'feature encoder changed during validation cache')
        state.update(caches=loader.records,cache_bytes=loader.bytes,ledger=ledger.snapshot(),
                     payload_events=gate.events,denied_payloads=gate.denials)
        base.durable_json(output/'training.json',state)
        return state
    except BaseException as error:
        base.durable_json(output/'stopped.json',dict(error=repr(error),events=access.events,
                          ledger=ledger.snapshot(),payload_events=gate.events,no_automatic_retry=True))
        raise
