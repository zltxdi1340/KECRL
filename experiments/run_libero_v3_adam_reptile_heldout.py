"""Target-only fixed500 adaptation from the audited source priors."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import torch

from experiments import audit_libero_v3_adam_reptile_validation as audit
from experiments import libero_v3_adam_reptile_heldout_protocol as p
from experiments import run_libero_v3_adam_reptile_validation as old
from experiments.libero_formal_execution import Ledger
from experiments.libero_v3_context_free_abc_execution import load_checkpoint, save_checkpoint
from experiments.run_libero_v3_source_abc import batch, checkpoint_value
from src.algorithms.libero_bc_adam_reptile_v1 import adam_step

base=old.base
PROFILE='fixed_v3_adam_reptile_heldout'
TRAIN_STATUS='complete_adam_reptile_heldout_adaptation'
AUDIT_STATUS='passed_independent_adam_reptile_heldout_training'


def identities():
    return [(t,s,a) for t in p.TASKS for s in p.SEEDS for a in p.ARMS]


def checkpoint(cfg,identity):
    t,s,a=identity
    return Path(cfg['checkpoints'])/f'target-{t}-{s}-{a}-last500.pt'


def caps(cfg):
    return dict(source_outer=0,source_forward=0,source_backward=0,source_inner=0,source_sha=0,
        source_checkpoints=6,target_updates=13500,target_forward=13500,target_backward=13500,
        spatial_readout=27000,target_checkpoints=27,window_cache=3,cache_encoder=768,
        cache_image_rows=61440,dataset_items=3072,hdf5_slices=15360,hdf5_opens=6,
        public_sha=1,public_load=1,initial_reads=0,native_steps=0,sealed_role_reads=0)


class BudgetLedger(old.BudgetLedger):
    def __init__(self,cfg):
        self.cfg=cfg
        Ledger.__init__(self,caps(cfg),seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


class PayloadGate(old.PayloadGate):
    def __init__(self,cfg,inputs,*,audit=False):
        old.source_access.base.legacy.PayloadGate.__init__(self)
        self.audit,self.cache=audit,None
        p.require(set(inputs['sources'])=={str(t) for t in p.TASKS},'only held-out support paths')
        self.sources={str(Path(x['path']).resolve()):int(k) for k,x in inputs['sources'].items()}
        self.allowed={str(Path(inputs['public_weights']['path']).resolve()):{'hash','load'}}
        for x in cfg['source_lineage']['sources']:
            self.allowed[x['checkpoint']['path']]={'hash','load'}
        for ident in identities():
            self.allowed[str(checkpoint(cfg,ident).resolve())]={'hash','load'} if audit else {'write','hash'}
        self.priors_loaded=False
        self.tasks=[]

    @contextmanager
    def support(self,task):
        p.require(self.priors_loaded and not self.audit and self.cache is None
                  and task in p.TASKS and task not in self.tasks,'six frozen priors before held-out support')
        self.tasks.append(task)
        self.cache=(task,'meta_support',None)
        self.events.append(dict(operation='cache_scope',task=task,role='meta_support'))
        try:
            yield
        finally:
            self.cache=None

    def operation(self,path,kind):
        if str(Path(path).resolve()) in self.sources and kind=='hash':
            raise PermissionError('held-out HDF whole-container SHA touches sealed query bytes')
        return super().operation(path,kind)


class FeatureCache(old.SourceCache):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.split=deepcopy(self.split)
        roles=self.split['demonstration_indices_by_task_role']
        support=roles['heldout_query_spi']['adaptation_support']
        p.require(support==list(range(30)),'fixed held-out support')
        roles['heldout_query_spi']={'meta_support':support}
        self.verified.update(p.TASKS)


def profile(cfg):
    return {**old.real_profile(cfg),'name':PROFILE}


def priors(cfg,models,gate,public,ledger=None):
    blank={}
    audited={x['seed']:x['initial_hash'] for x in cfg['source_lineage']['init0']}
    for seed in p.SEEDS:
        policy=models['blank_policy'](seed,public)
        signature=old.tensor_hash(policy.state_dict())
        p.require(signature==audited[seed],'A init0 same as audited source cohort')
        blank[seed,p.A]=(policy,signature,None)
    for row in cfg['source_lineage']['sources']:
        seed,arm=row['seed'],row['arm']
        item=row['checkpoint']
        cp=load_checkpoint(item,gate) if ledger is None else ledger.call('source_checkpoints',load_checkpoint,item,gate)
        ref=blank[seed,p.A][0]
        model=deepcopy(ref)
        p.require(cp['identity']==dict(seed=seed,arm=arm) and cp['updates']==200
                  and cp['initial_hash']==audited[seed] and cp['initial_frozen']==old.frozen_hash(ref),
                  'same C/R last200 origins')
        model.load_state_dict(cp['state_dict'],strict=True)
        p.require(old.tensor_hash(model.state_dict())==row['final_hash']==cp['final_hash']
                  and old.frozen_hash(model)==old.frozen_hash(ref),'frozen source weights')
        blank[seed,arm]=(model,cp['final_hash'],item)
    p.require(set(blank)=={(s,a) for s in p.SEEDS for a in p.ARMS},'all fixed A/C/R priors')
    gate.priors_loaded=True
    return blank


def train_core(cfg,inputs,models,public,*,gate,ledger,device,cache_factory=FeatureCache):
    output=Path(cfg['output'])/'train'
    output.mkdir(exist_ok=False)
    Path(cfg['checkpoints']).mkdir(exist_ok=False)
    base.fsync_directory(output.parent)
    base.fsync_directory(Path(cfg['checkpoints']).parent)
    fixed=priors(cfg,models,gate,public,ledger)
    encoder=models['blank_policy'](p.SEEDS[0],public).to(device)
    frozen=old.frozen_hash(encoder)
    loader=cache_factory(cfg,inputs,encoder.visual_encoder,gate,ledger)
    targets=[]
    with old.source_access.observed_training(ledger) as mode:
        mode['phase']='target'
        for task in p.TASKS:
            with gate.support(task):
                data,_=loader.build(task,'meta_support')
            data={k:v.to(device) for k,v in data.items()}
            for seed in p.SEEDS:
                plan=p.target_plan(seed,task,len(data['actions']))
                for arm in p.ARMS:
                    origin,sig,source=fixed[seed,arm]
                    model=deepcopy(origin).to(device).train()
                    route=models['validate'](model)
                    optimizer=torch.optim.Adam([v for _,v in route],**p.ADAM)
                    losses=[ledger.call('target_updates',adam_step,model,route,optimizer,
                        batch(data,x['support'],device),learn=lambda f:f()) for x in plan]
                    p.require(old.frozen_hash(model)==frozen and old.tensor_hash(origin.state_dict())==sig,
                              'frozen parameters or origin changed')
                    ident=dict(probe=task,seed=seed,arm=arm)
                    value=checkpoint_value(model,optimizer,identity=ident,updates=500,
                        names=[k for k,_ in route],initial_hash=sig,initial_frozen=frozen)
                    item=save_checkpoint(checkpoint(cfg,(task,seed,arm)),value,gate,ledger,'target_checkpoints')
                    targets.append(dict(**ident,checkpoint=item,initial_hash=sig,frozen=frozen,updates=500,losses=losses,
                        source_checkpoint=source,batch_hash=base.json_hash(plan)))
                    del model,route,optimizer,value
            del data
    p.require(old.frozen_hash(encoder)==frozen,'encoder changed')
    result=dict(status=TRAIN_STATUS,profile=models['name'],targets=targets,caches=loader.records,
                payload_events=gate.events,denied_payloads=gate.denials,ledger=ledger.snapshot())
    base.durable_json(output/'training.json',result)
    return result


def independent_training(cfg,inputs,models,public,raw,gate):
    from experiments.audit_libero_v3_source_abc import Checks,cache_check,checkpoint_check
    from types import FunctionType,SimpleNamespace
    c=Checks()
    fixed=priors(cfg,models,gate,public)
    c.equal((raw['status'],raw['profile']),(TRAIN_STATUS,models['name']),'primary complete')
    c.equal(raw['denied_payloads'],[],'no denied payload attempts')
    c.equal([(r['probe'],r['seed'],r['arm']) for r in raw['targets']],identities(),'exact target roster')
    c.equal([(x['task'],x['role']) for x in raw['caches']],[(t,'meta_support') for t in p.TASKS],'only admitted caches')
    c.equal([(x['task'],x['role']) for x in raw['payload_events'] if x['operation']=='cache_scope'],
            [(t,'meta_support') for t in p.TASKS],'actual distinct cache scopes')
    helper=FunctionType(cache_check.__code__,{**cache_check.__globals__,'e':SimpleNamespace(
        science=SimpleNamespace(SOURCES=p.TASKS,HDF5_FIELDS=audit.old.e.science.HDF5_FIELDS))})
    n={}
    calls=dict.fromkeys(caps(cfg),0)
    calls.update(source_checkpoints=6,public_sha=1,public_load=1,window_cache=3,hdf5_opens=6)
    for row in raw['caches']:
        task=row['task']
        helper(row,cfg,c)
        c.equal(row['source'],inputs['sources'][str(task)],'target support metadata')
        c.equal(row['access']['task_role'],'heldout_query_spi','task role')
        n[task]=len(row['windows'])
        calls['dataset_items']+=n[task]
        calls['hdf5_slices']+=len(row['slices'])
        calls['cache_image_rows']+=20*n[task]
        calls['cache_encoder']+=2*((n[task]+7)//8)
    schedules={}
    for t in p.TASKS:
        for s in p.SEEDS:
            g=torch.Generator(device='cpu').manual_seed(s+10000*t+777)
            schedules[t,s]=base.json_hash([{'support':torch.randint(0,n[t],(8,),generator=g).tolist()} for _ in range(500)])
    for row in raw['targets']:
        t,s,a=(row[k] for k in ('probe','seed','arm'))
        origin,sig,source=fixed[s,a]
        c.equal(row['initial_hash'],sig,'same independently verified source bytes')
        c.equal(row['frozen'],old.frozen_hash(origin),'frozen backbone signature')
        c.equal(row['source_checkpoint'],source,'source checkpoint')
        c.equal(row['updates'],500,'exact500')
        c.equal(row['batch_hash'],schedules[t,s],'independent paired batch plan')
        c.require(len(row['losses'])==500 and all(0<=x<float('inf') for x in row['losses']),'all observed losses')
        c.equal(row['checkpoint']['path'],str(checkpoint(cfg,(t,s,a))),'bound artifact path')
        cp=load_checkpoint(row['checkpoint'],gate)
        checkpoint_check(cp,deepcopy(origin),dict(probe=t,seed=s,arm=a),500,origin,c)
        calls['target_checkpoints']+=1
        for key in ('target_updates','target_forward','target_backward'):
            calls[key]+=500
        calls['spatial_readout']+=1000
    c.equal(raw['ledger']['caps'],caps(cfg),'bound caps')
    c.equal(raw['ledger']['counts'],{k:dict(attempted=v,completed=v) for k,v in calls.items()},'actual ledger')
    return dict(status=AUDIT_STATUS,checks=c.count,targets=raw['targets'],actual_operations=calls,profile=models['name'])
