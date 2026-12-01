"""Constant-generator training admission, actual compute and durable receipts."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path

from experiments import libero_v3_context_free_abc_protocol as science
from experiments import libero_v3_source_abc_execution as legacy
from experiments import libero_v3_source_abc_eval_recovery as persistence
from experiments.libero_formal_execution import Ledger

ROOT, require, pin = science.ROOT, science.require, science.pin
ARMS, SEEDS = science.ARMS, science.SEEDS
LOG = ROOT / 'logs/libero-v3-context-free-abc-execution-20261123-v1'
BINDING = ROOT / 'configs/libero-v3-context-free-abc-train-binding_v1.json'
CONTRACT = ROOT / 'configs/libero-v3-context-free-abc-execution-contract_v1.json'
AUTH = ROOT / 'configs/libero-v3-context-free-abc-train-authorization_v1.json'
CODE = ['experiments/libero_v3_context_free_abc_execution.py',
    'experiments/run_libero_v3_context_free_abc.py',
    'experiments/audit_libero_v3_context_free_abc.py',
    'experiments/execute_libero_v3_context_free_abc.py']
TEST = 'tests/test_libero_v3_context_free_abc_execution.py'
DOC = 'docs/libero-v3-context-free-abc-execution-contract-2026-11-23.md'
TRAIN_STATUS = 'complete_context_free_ABC_training_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_context_free_ABC_training_audit'
COMPLETE_STATUS = 'complete_independently_audited_context_free_ABC_training'
tensor_hash, frozen_hash, cpu_copy = legacy.tensor_hash, legacy.frozen_hash, legacy.cpu_copy
json_hash, checked_pin, runtime = legacy.json_hash, legacy.checked_pin, legacy.runtime
durable_json, fsync_directory = persistence.durable_json, persistence.fsync_directory


def declared_inputs(cfg):
    # Definitions only: no source/weight/initial contents, SHA, or stat calls.
    value = legacy.declared_inputs(cfg)
    return {key:value[key] for key in ['sources','public_weights']}


def caps(cfg):
    b=cfg['budgets']
    return dict(generator_instances=18,cache_models=2,initial_tensor_sets=6,
        source_outer=600,source_data_gradients=4800,identity_pullbacks=2400,source_inner=1200,
        target_updates=9000,target_backward=9000,source_forward=4800,target_forward=9000,query_forward=0,
        spatial_readout=27600,cache_encoder=b['frozen_encoder_calls_cache_max'],
        cache_image_rows=b['frozen_encoder_image_rows_cache_max'],window_cache=18,
        dataset_items=b['dataset_items_max'],hdf5_opens=36,hdf5_slices=b['hdf5_slice_calls_max'],
        source_sha=10,public_sha=1,public_load=1,source_checkpoints=12,target_checkpoints=18,
        source_gradient_coordinates=b['source_gradient_coordinates'],
        identity_coordinates=b['source_task_gradient_coordinates'],
        source_inner_coordinates=b['source_inner_coordinate_writes'],
        source_outer_coordinates=b['generator_optimizer_coordinate_writes'],
        target_update_coordinates=b['target_adaptation_coordinate_writes'],frozen_checks=6052,
        initial_reads=0,native_steps=0,sealed_role_reads=0)


class BudgetLedger(legacy.BudgetLedger):
    def __init__(self,cfg):
        self.cfg=cfg
        Ledger.__init__(self,caps(cfg),seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


class FoldAccess(science.SourcePartitionGate):
    def __init__(self,probe,events):
        super().__init__(probe);self.events=events;self.reads=set()
    def admit(self,task,role):
        purpose='probe_adaptation' if task==self.probe else 'source_update'
        self.plan_admits(task,role,purpose)
        require((task,role) not in self.reads,'one cache per fold/role')
        self.reads.add((task,role))
        self.events.append(dict(event='cache_admitted',probe=self.probe,task=task,role=role))
    def source_complete(self,seed,arm,updates):
        super().source_complete(seed,arm,updates)
        self.events.append(dict(event='source50_complete',probe=self.probe,seed=seed,arm=arm))
    def target_complete(self,seed,arm,updates):
        super().target_complete(seed,arm,updates)
        self.events.append(dict(event='target500_complete',probe=self.probe,seed=seed,arm=arm))


def checkpoint_paths(cfg):
    root=Path(cfg['checkpoints'])
    return [root/f'{kind}-{probe}-{seed}-{arm}-last{steps}.pt'
        for kind,steps,arms in [('source',50,ARMS[1:]),('target',500,ARMS)]
        for probe in [0,1] for seed in SEEDS for arm in arms]


class PayloadGate(legacy.PayloadGate):
    def __init__(self,cfg,inputs,*,audit=False):
        super().__init__();self.audit=audit;self.cache=None
        self.sources={str(Path(item['path']).resolve()):int(task) for task,item in inputs['sources'].items()}
        self.allowed={str(Path(inputs['public_weights']['path']).resolve()):{'hash','load'}}
        for path in checkpoint_paths(cfg):self.allowed[str(path.resolve())]={'hash','load'} if audit else {'write','hash'}
    @contextmanager
    def cache_scope(self,access,task,role):
        require(not self.audit and self.cache is None,'one primary source cache scope')
        access.admit(task,role)
        self.cache=(task,role,access.probe)
        self.events.append(dict(operation='cache_scope',task=task,role=role,probe=access.probe))
        try:yield
        finally:self.cache=None
    @contextmanager
    def operation(self,path,kind):
        resolved=str(Path(path).resolve())
        if resolved in self.sources:
            require(not self.audit and self.cache is not None and kind in ['hash','load']
                and self.sources[resolved]==self.cache[0],'source hash/open outside admitted cache role')
        else:require(kind in self.allowed.get(resolved,set()),'payload outside context-free training scope')
        with super().operation(path,kind):yield


def save_checkpoint(path,value,gate,ledger,key):
    import torch
    path=Path(path);ledger.begin(key)
    with gate.operation(path,'write'):
        with path.open('xb') as handle:
            torch.save(cpu_copy(value),handle);handle.flush();os.fsync(handle.fileno())
        fsync_directory(path.parent)
    ledger.finish(key)
    with gate.operation(path,'hash'):return pin(path)


def load_checkpoint(item,gate):
    import torch
    with gate.operation(item['path'],'hash'):require(pin(item['path'])==item,'checkpoint SHA differs')
    with gate.operation(item['path'],'load'):return torch.load(item['path'],map_location='cpu',weights_only=True)


def policy_state(generator_state):
    require(generator_state and all(name.startswith('template.') for name in generator_state), 'no context or non-policy source state allowed')
    return {name[len('template.'):]:value for name,value in generator_state.items()}


class ComputeMonitor(legacy.ComputeMonitor):
    def __init__(self,ledger,profile,progress_path):
        super().__init__(ledger,profile);self.progress_path=Path(progress_path)
        self.update_records=0
    @contextmanager
    def scope(self,kind,**identity):
        self.source_ids=[];self.target_step=0
        with super().scope(kind,**identity):yield
    def register(self,model):
        if self.active and self.active['kind']=='source' and self.temp is not None:
            require(self.temp.get('pulled',False),'source policy discarded before identity transfer')
        return super().register(model)
    def identity(self,spi,gradients):
        import torch
        require(self.active and self.active['kind']=='source' and self.temp is not None
            and self.temp['calls']==2 and not self.temp.get('pulled',False),'identity after exactly2 data gradients')
        task=spi.parameter_binding['task_id'];require(task==self.temp['task'] and task!=self.active['probe'],'identity task differs')
        require(task not in self.source_ids,'duplicate identity task')
        require(len(gradients)==len(self.temp['params']) and all(g.shape==p.shape and g.dtype==p.dtype
            and not g.requires_grad and bool(torch.isfinite(g).all()) for g,p in zip(gradients,self.temp['params'])), 'identity gradient route differs')
        require(self.check_frozen(self.temp['model'])==self.temp['frozen'],'source policy changed frozen state')
        self.ledger.begin('identity_pullbacks');self.ledger.begin('identity_coordinates',self.profile['policy_parameters'])
        self.ledger.finish('identity_pullbacks');self.ledger.finish('identity_coordinates',self.profile['policy_parameters'])
        self.temp['pulled']=True;self.source_tasks+=1;self.source_ids.append(task)
        self.trace.append(dict(**self.active,operation='identity_pullback',task=task,coordinates=self.profile['policy_parameters']))
    def progress(self,status,identity):
        durable_json(self.progress_path,dict(status=status,identity=identity,
            reserved_parameter_updates=1 if status=='update_admitted' else 0,
            completed_update_records=self.update_records,ledger=self.ledger.snapshot()),replace=True)
    @contextmanager
    def installed(self):
        import torch
        old_grad,old_step,old_backward,old_add=torch.autograd.grad,torch.optim.Adam.step,torch.Tensor.backward,torch.Tensor.add_
        old_engine=torch.autograd.backward;engine=False;optimizer_admitted=False
        def grad(*args,**kwargs):
            require(self.active and self.active['kind']=='source' and self.temp is not None,'functional gradient outside source')
            require('grad_outputs' not in kwargs,'generator VJP forbidden for constant initialization')
            parameters=tuple(args[1] if len(args)>1 else kwargs['inputs'])
            require(kwargs.get('allow_unused') is False and kwargs.get('create_graph') is False
                and all(p.requires_grad for p in parameters),'trainable first-order gradients only')
            require(tuple(map(id,parameters))==tuple(map(id,self.temp['params'])) and self.temp['calls']<2,'data-gradient route/order')
            if self.temp['calls']==1:
                expected=len(parameters) if self.active['arm']==ARMS[1] else 0
                require(len(self.temp['writes'])==expected,'inner SGD coverage differs')
            n=sum(p.numel() for p in parameters);require(n==self.profile['policy_parameters'],'data gradient coordinates')
            self.ledger.begin('source_data_gradients');self.ledger.begin('source_gradient_coordinates',n)
            result=old_grad(*args,**kwargs)
            self.ledger.finish('source_data_gradients');self.ledger.finish('source_gradient_coordinates',n)
            self.temp['calls']+=1
            self.trace.append(dict(**self.active,operation='source_data_gradients',task=self.temp['task'],coordinates=n))
            return result
        def add(tensor,*args,**kwargs):
            if self.active and self.active['kind']=='source' and self.temp is not None:
                if id(tensor) in {id(p) for p in self.temp['params']}:
                    require(self.active['arm']==ARMS[1] and self.temp['calls']==1 and id(tensor) not in self.temp['writes'],'extra inner SGD')
                    if not self.temp['inner']:self.ledger.begin('source_inner');self.temp['inner']=True
                    self.ledger.begin('source_inner_coordinates',tensor.numel())
                    value=old_add(tensor,*args,**kwargs)
                    self.ledger.finish('source_inner_coordinates',tensor.numel());self.temp['writes'].add(id(tensor))
                    if len(self.temp['writes'])==len(self.temp['params']):self.ledger.finish('source_inner')
                    return value
                if id(tensor) in getattr(self,'optimizer_ids',()):require(optimizer_admitted,'direct omega add outside Adam')
            return old_add(tensor,*args,**kwargs)
        def step(optimizer,*args,**kwargs):
            nonlocal optimizer_admitted
            require(self.active and self.active['kind'] in ['source','target'],'optimizer outside training scope')
            kind=self.active['kind'];params=tuple(p for group in optimizer.param_groups for p in group['params'])
            n=sum(p.numel() for p in params)
            expected_ids=self.optimizer_ids if kind=='source' else tuple(id(p) for p in self.last_policy.parameters() if p.requires_grad)
            require(tuple(map(id,params))==expected_ids and all(p.requires_grad for p in params)
                and n==self.profile['policy_parameters']==self.profile['generator_parameters'],'optimizer route/capacity')
            if kind=='source':require(self.source_tasks==4 and self.source_ids==[t for t in science.SOURCES if t!=self.active['probe']],'exact4 identities before source Adam')
            else:require(self.target_step<500,'target500 cap')
            key,coords=('source_outer','source_outer_coordinates') if kind=='source' else ('target_updates','target_update_coordinates')
            identity=dict(self.active)
            if kind=='target':identity['update']=self.target_step
            self.ledger.begin(key);self.ledger.begin(coords,n);self.progress('update_admitted',identity)
            optimizer_admitted=True
            try:result=old_step(optimizer,*args,**kwargs)
            finally:optimizer_admitted=False
            self.ledger.finish(key);self.ledger.finish(coords,n)
            self.trace.append(dict(**identity,operation=key,coordinates=n));self.target_step+=int(kind=='target')
            self.update_records+=1;self.progress('update_completed',identity)
            return result
        def backward(tensor,*args,**kwargs):
            nonlocal engine
            require(self.active and self.active['kind']=='target' and not engine,'backward outside target')
            engine=True
            try:return old_backward(tensor,*args,**kwargs)
            finally:engine=False
        def engine_backward(*args,**kwargs):
            require(engine,'direct autograd.backward forbidden')
            return self.ledger.call('target_backward',old_engine,*args,**kwargs)
        torch.autograd.grad,torch.optim.Adam.step,torch.Tensor.backward,torch.Tensor.add_=grad,step,backward,add
        torch.autograd.backward=engine_backward
        try:yield self
        finally:
            torch.autograd.grad,torch.optim.Adam.step,torch.Tensor.backward,torch.Tensor.add_=old_grad,old_step,old_backward,old_add
            torch.autograd.backward=old_engine


def contract(cfg):
    return dict(kind='context_free_ABC_training_execution_v1',science=pin(science.CONFIG),scientific_freeze=pin(science.FREEZE),
        train_caps=caps(cfg),declared_inputs=declared_inputs(cfg),
        fold_barrier='all6 source50 before probe support SHA/open; probe query sealed forever',
        identity_initialization='target initial complete state equals corresponding source template last50; A equals fixed initial template',
        initial_pairs='same seed source3 schema/tensors exact; independent storage',
        persistence='fsync final checkpoint+directory; per-update durable admission and completion ledger',
        independent_audit=dict(fresh_CPU=True,checkpoint_reads=30,public_weight_loads=1,HDF5_reads=0,
            initial_bank_reads=0,Policy_forwards=0,gradients=0,updates=0,native_steps=0),
        initial_bank_access=False,physical_environment_access=False,no_automatic_retry=True,
        preparation_only=True,later_partitions_unlocked=False)


def authority(cfg):
    return dict(authority='Current user: adapt execution, synthetic whole pipeline and prepare training binding only',
        science=pin(science.CONFIG),contract=pin(CONTRACT),binding_preparation_only=True,
        real_launch_requires_next_explicit_command=True,training_payload_scope=declared_inputs(cfg),
        probe_query_allowed=False,initial_bank_allowed=False,environment_allowed=False,
        validation_allowed=False,heldout_allowed=False,qualification_allowed=False)


def verify_synthetic_metadata(proof):
    required={'human_audit':LOG/'human/audit.json','human_primary':LOG/'human/output/train/training.json'}
    for key,path in required.items():
        require(Path(proof[key]['path']).resolve()==path,'only durable current synthetic metadata may be verified')
    for key in required:require(pin(proof[key]['path'])==proof[key],'durable synthetic evidence missing/changed: '+key)


def preflight(binding=BINDING):
    cfg,freeze=science.validate_freeze();require(Path(binding).resolve()==BINDING,'fixed context-free train binding')
    b=json.loads(BINDING.read_text())
    require(b['status']=='bound_context_free_training_before_payload' and b['science']==pin(science.CONFIG)
        and b['scientific_freeze']==pin(science.FREEZE) and b['contract']==pin(CONTRACT)
        and json.loads(CONTRACT.read_text())==contract(cfg),'context-free binding/contract changed')
    require(b['authorization']==pin(AUTH) and json.loads(AUTH.read_text())==authority(cfg),'preparation authority changed')
    require(b['declared_inputs']==declared_inputs(cfg) and b['payload_reads_before_binding']==b['payload_SHA_before_binding']==0,'premature payload access')
    for item in b['code_dependencies']:require(science.old.is_code_or_definition_path(item['path']),'raw research in code closure')
    for item in b['validation']:
        require(Path(item['path']).parent==LOG and Path(item['path']).suffix in ['.log','.xml','.json'],'current validation only')
    for item in b['code_dependencies']+b['validation']:require(pin(item['path'])==item,'execution dependency changed: '+item['path'])
    proof=next((x for x in b['validation'] if Path(x['path']).name=='verification.json'),None)
    require(proof is not None,'synthetic verification missing')
    verify_synthetic_metadata(json.loads(Path(proof['path']).read_text()))
    closure={x['path']:x['sha256'] for x in b['code_dependencies']}
    require({x['path']:x['sha256'] for x in freeze['dependencies']}.items()<=closure.items(),'science closure missing')
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[science.FREEZE,CONTRACT,AUTH]:
        require(closure.get(str(path))==pin(path)['sha256'],'execution component unbound')
    return cfg,b


def claim(cfg,binding):
    output=Path(cfg['output']);require(not Path(cfg['checkpoints']).exists(),'new checkpoint namespace required')
    output.mkdir(parents=True,exist_ok=False);fsync_directory(output.parent)
    durable_json(output/'train-started.json',dict(stage='train',binding=binding,pid=os.getpid(),no_automatic_retry=True))
