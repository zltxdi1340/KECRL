"""Four-arm admission and observed K1/K5 compute with durable update journals."""
from __future__ import annotations

from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import xml.etree.ElementTree as ET

from experiments import libero_v3_inner_horizon_freeze as science
from experiments import libero_v3_context_free_abc_execution as base
from experiments.libero_formal_execution import Ledger
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as learning

ROOT, require, pin = science.ROOT, science.require, science.pin
ARMS, SEEDS = list(learning.ARMS), list(science.SEEDS)
LOG = ROOT/'logs/libero-v3-inner-horizon-execution-20261202-v1'
BINDING = ROOT/'configs/libero-v3-inner-horizon-train-binding_v1.json'
CONTRACT = ROOT/'configs/libero-v3-inner-horizon-execution-contract_v1.json'
AUTH = ROOT/'configs/libero-v3-inner-horizon-train-authorization_v1.json'
CODE = ['experiments/libero_v3_inner_horizon_execution.py',
        'experiments/run_libero_v3_inner_horizon.py',
        'experiments/audit_libero_v3_inner_horizon.py',
        'experiments/execute_libero_v3_inner_horizon.py',
        'experiments/libero_v3_inner_horizon_freeze.py',
        'experiments/libero_process_watchdog_v2.py']
TEST = 'tests/test_libero_v3_inner_horizon_execution.py'
DOC = science.DOC
TRAIN_STATUS = 'complete_inner_horizon_training_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_inner_horizon_training_audit'
COMPLETE_STATUS = 'complete_independently_audited_inner_horizon_training'
tensor_hash, frozen_hash, cpu_copy = base.tensor_hash, base.frozen_hash, base.cpu_copy
json_hash, checked_pin = base.json_hash, base.checked_pin
durable_json, fsync_directory = base.durable_json, base.fsync_directory
save_checkpoint, load_checkpoint, policy_state, claim = base.save_checkpoint, base.load_checkpoint, base.policy_state, base.claim


def check_seed(seed):
    require(type(seed) is int and seed in SEEDS,'fixed new seed required')


def runtime(cfg):
    device,gpu=base.runtime(cfg)
    import torch
    require(torch.cuda._get_nvml_device_index(0)==0,'logical CUDA0 must map to bound physical GPU0')
    return device,gpu


def declared_inputs(cfg):
    return base.declared_inputs(cfg)


def caps(cfg, parameters=science.protocol.POLICY_PARAMETERS):
    b=cfg['cache_budget'];P=parameters
    require(type(P) is int and P>0,'actual parameter capacity required')
    return dict(generator_instances=24,cache_models=2,initial_tensor_sets=6,
        source_outer=3600,source_data_gradients=48000,identity_pullbacks=14400,source_inner=28800,
        target_updates=12000,target_backward=12000,source_forward=48000,target_forward=12000,
        query_forward=0,spatial_readout=120000,cache_encoder=b['frozen_encoder_calls_max'],
        cache_image_rows=b['frozen_encoder_image_rows_max'],window_cache=18,dataset_items=b['dataset_items_max'],
        hdf5_opens=36,hdf5_slices=b['hdf5_slices_max'],source_sha=10,public_sha=1,public_load=1,
        source_checkpoints=18,target_checkpoints=24,source_gradient_coordinates=48000*P,
        identity_coordinates=14400*P,source_inner_coordinates=28800*P,source_outer_coordinates=3600*P,
        target_update_coordinates=12000*P,frozen_checks=36070,initial_reads=0,native_steps=0,sealed_role_reads=0,
        telemetry_tasks=14400,telemetry_updates=3600,telemetry_inner_support=33600,
        telemetry_norms=24000,telemetry_norm_coordinates=24000*P,
        telemetry_support_clips=28800,telemetry_outer_clips=3600)


class BudgetLedger(base.BudgetLedger):
    def __init__(self,cfg,parameters=science.protocol.POLICY_PARAMETERS):
        self.cfg=cfg
        Ledger.__init__(self,caps(cfg,parameters),seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


class FoldAccess(science.protocol.SourcePartitionGate):
    def __init__(self,probe,events):
        super().__init__(probe);self.events=events;self.reads=set()

    def admit(self,task,role):
        purpose='probe_adaptation' if task==self.probe else 'source_update'
        self.plan_admits(task,role,purpose)
        require((task,role) not in self.reads,'one cache per fold/role')
        self.reads.add((task,role));self.events.append(dict(event='cache_admitted',probe=self.probe,task=task,role=role))

    def source_complete(self,seed,arm,updates):
        super().source_complete(seed,arm,updates)
        self.events.append(dict(event='source200_complete',probe=self.probe,seed=seed,arm=arm))

    def target_complete(self,seed,arm,updates):
        super().target_complete(seed,arm,updates)
        self.events.append(dict(event='target500_complete',probe=self.probe,seed=seed,arm=arm))


def checkpoint_paths(cfg):
    return [Path(cfg['checkpoints'])/f'{kind}-{probe}-{seed}-{arm}-last{steps}.pt'
        for kind,steps,arms in [('source',200,ARMS[1:]),('target',500,ARMS)]
        for probe in (0,1) for seed in SEEDS for arm in arms]


class PayloadGate(base.PayloadGate):
    def __init__(self,cfg,inputs,*,audit=False):
        base.legacy.PayloadGate.__init__(self)
        self.audit,self.cache=audit,None
        self.sources={str(Path(row['path']).resolve()):int(task) for task,row in inputs['sources'].items()}
        self.allowed={str(Path(inputs['public_weights']['path']).resolve()):{'hash','load'}}
        for path in checkpoint_paths(cfg):
            self.allowed[str(path.resolve())]={'hash','load'} if audit else {'write','hash'}


def append_journal(path,value):
    path=Path(path);fresh=not path.exists()
    with path.open('a',encoding='utf-8') as handle:
        handle.write(science.canonical(value)+'\n');handle.flush();os.fsync(handle.fileno())
    if fresh:fsync_directory(path.parent)


class ComputeMonitor(base.legacy.ComputeMonitor):
    """Intercept real operations; declarations in learner receipts are rechecked."""
    def __init__(self,ledger,profile,progress_path):
        super().__init__(ledger,profile)
        self.progress_path=Path(progress_path);self.update_records=0;self.clipping_totals={}

    @contextmanager
    def scope(self,kind,**identity):
        check_seed(identity.get('seed'))
        require(type(identity.get('probe')) is int and identity['probe'] in (0,1),'probe0/1')
        require(kind in ('source','target') and identity.get('arm') in (ARMS[1:] if kind=='source' else ARMS),'four-arm scope')
        if kind=='source':require(type(identity.get('update')) is int and 0<=identity['update']<200,'source200 scope')
        self.source_ids=[];self.target_step=0;self.task_rows=[];self.outer_clip=None;self.telemetry_committed=False
        if kind=='source':self.ledger.begin('telemetry_updates')
        with super().scope(kind,**identity):
            yield
            if kind=='source':require(self.telemetry_committed,'missing durable source telemetry')

    def register(self,model):
        if self.active and self.active['kind']=='source' and self.temp is not None:
            require(self.temp.get('pulled') and self.temp.get('recorded'),'discarded task before identity/telemetry')
        value=super().register(model)
        if self.active['kind']=='source':
            self.ledger.begin('telemetry_tasks')
            self.temp.update(losses=[],loss_tensors=[],norms={},clips=[],sgd_done=0,
                             batches=[],recorded=False)
        return value

    def identity(self,spi,gradients):
        import torch
        t=self.temp;K=learning.INNER_STEPS[self.active['arm']]
        require(t and t['calls']==max(1,K)+1 and t['sgd_done']==K and not t.get('pulled'),
                'identity must follow the terminal query after all K steps')
        task=spi.parameter_binding['task_id']
        require(task==t['task'] and task not in self.source_ids and task!=self.active['probe'],'identity task/order')
        require(len(gradients)==len(t['params']) and all(g.shape==p.shape and g.dtype==p.dtype
            and not g.requires_grad and bool(torch.isfinite(g).all()) for g,p in zip(gradients,t['params'])),
            'finite detached full policy identity gradient')
        require(self.check_frozen(t['model'])==t['frozen'],'inner frozen state changed')
        for key,n in [('identity_pullbacks',1),('identity_coordinates',self.profile['policy_parameters'])]:
            self.ledger.begin(key,n);self.ledger.finish(key,n)
        t['pulled']=True;self.source_tasks+=1;self.source_ids.append(task)
        self.trace.append(dict(**self.active,operation='identity_pullback',task=task,coordinates=self.profile['policy_parameters']))

    def record_task(self,receipt):
        t=self.temp;K=learning.INNER_STEPS[self.active['arm']]
        require(t.get('pulled') and not t['recorded'],'one task receipt after pullback')
        norms=t['norms'];inner=[]
        for index in range(max(1,K)):
            norm,scale=t['clips'][index] if K else (norms['support'],None)
            inner.append(dict(index=index,support_loss=t['losses'][index],support_gradient_norm=norm,
                              clip_scale=scale,clipped=scale is not None and scale<1.))
        first=inner[0]
        expected=dict(task_id=t['task'],support_loss=t['losses'][0],query_loss=t['losses'][-1],
            support_gradient_norm=first['support_gradient_norm'],query_gradient_norm=norms['query'],
            task_gradient_norm=norms['query'] if K else norms['task'],support_clip_applied=bool(K),
            support_clip_scale=first['clip_scale'],support_clip_triggered=any(x['clipped'] for x in inner),
            support_clip_events=K,support_clipped_events=sum(x['clipped'] for x in inner),inner=inner,
            support_minibatch_reused=True,
            support_loss_positions='before each inner update; no extra post-K support forward',
            query_position='after all inner updates' if K else 'unadapted')
        require(science.canonical(receipt['telemetry'])==science.canonical(expected),'unobserved task telemetry')
        self.task_rows.append(expected);t['recorded']=True
        self.ledger.finish('telemetry_tasks');self.ledger.begin('telemetry_inner_support',len(inner))
        self.ledger.finish('telemetry_inner_support',len(inner))

    def progress(self,status,identity):
        value=dict(status=status,identity=identity,reserved_parameter_updates=int(status=='update_admitted'),
            completed_update_records=self.update_records,ledger=self.ledger.snapshot())
        append_journal(self.progress_path.with_name('updates.jsonl'),dict(status=status,identity=identity,
            sequence=self.update_records+int(status=='update_admitted')))
        durable_json(self.progress_path,value,replace=True)

    def commit_telemetry(self,receipt):
        require(len(self.task_rows)==4 and self.outer_clip is not None and not self.telemetry_committed,'one four-task update telemetry')
        identity=tuple(self.active[k] for k in ['probe','seed','arm'])
        totals=self.clipping_totals.setdefault(identity,dict(support_events=0,support_clipped=0,outer_events=0,outer_clipped=0))
        require(totals['outer_events']==self.active['update'],'ordered source telemetry')
        totals['support_events']+=sum(x['support_clip_events'] for x in self.task_rows)
        totals['support_clipped']+=sum(x['support_clipped_events'] for x in self.task_rows)
        norm,scale=self.outer_clip;totals['outer_events']+=1;totals['outer_clipped']+=int(scale<1.)
        expected=dict(tasks=self.task_rows,preclip_mean_gradient_norm=norm,outer_clip_scale=scale,
            outer_clip_triggered=scale<1.,task_gradient_rms_dispersion=math.sqrt(max(0.,
                sum(x['task_gradient_norm']**2 for x in self.task_rows)/4-norm**2)),
            extra_gradient_norm_reductions=12 if self.active['arm']==learning.C else 4,
            cumulative_clipping=dict(totals),support_clipping_frequency=(
                totals['support_clipped']/totals['support_events'] if totals['support_events'] else None),
            outer_clipping_frequency=totals['outer_clipped']/totals['outer_events'])
        require(science.canonical(receipt['telemetry'])==science.canonical(expected),'update telemetry differs')
        self.ledger.finish('telemetry_updates');self.telemetry_committed=True
        append_journal(self.progress_path.with_name('source-telemetry.jsonl'),dict(identity=self.active,receipt=receipt))

    @contextmanager
    def installed(self):
        import torch
        saved=(torch.autograd.grad,torch.optim.Adam.step,torch.Tensor.backward,torch.Tensor.add_,torch.autograd.backward,
               learning.bc_loss_v3,learning.InnerHorizonLearner._extra_norm,learning.clip_with_telemetry)
        engine=False;optimizer_admitted=False
        def loss(model,batch):
            t=self.temp;K=learning.INNER_STEPS[self.active['arm']]
            require(t and model is t['model'] and len(t['losses'])==t['calls']<max(1,K)+1,'only planned source losses')
            if t['calls']<max(1,K) and t['batches']:require(batch is t['batches'][0],'K steps must reuse exact support batch')
            require(t['sgd_done']==min(t['calls'],K),'loss before complete prior SGD')
            value=saved[5](model,batch);scalar=float(value.detach())
            require(math.isfinite(scalar) and scalar>=0,'finite loss')
            t['losses'].append(scalar);t['loss_tensors'].append(value);t['batches'].append(batch)
            return value
        def grad(*args,**kwargs):
            t=self.temp
            require(self.active and self.active['kind']=='source' and t is not None and 'grad_outputs' not in kwargs,'source data gradient; VJP denied')
            params=tuple(args[1] if len(args)>1 else kwargs['inputs']);K=learning.INNER_STEPS[self.active['arm']]
            require(kwargs.get('create_graph') is False and kwargs.get('allow_unused') is False
                and tuple(map(id,params))==tuple(map(id,t['params'])) and all(p.requires_grad for p in params),
                'first-order trainable-only route')
            require(t['calls']<max(1,K)+1 and len(t['loss_tensors'])==t['calls']+1
                and args[0] is t['loss_tensors'][-1] and t['sgd_done']==min(t['calls'],K),'source gradient order')
            P=sum(p.numel() for p in params);require(P==self.profile['policy_parameters'],'source gradient capacity')
            for key,n in [('source_data_gradients',1),('source_gradient_coordinates',P)]:self.ledger.begin(key,n)
            result=saved[0](*args,**kwargs)
            for key,n in [('source_data_gradients',1),('source_gradient_coordinates',P)]:self.ledger.finish(key,n)
            t['calls']+=1
            self.trace.append(dict(**self.active,operation='source_data_gradients',task=t['task'],coordinates=P))
            return result
        def add(tensor,*args,**kwargs):
            t=self.temp
            if self.active and self.active['kind']=='source' and t is not None:
                if id(tensor) in {id(p) for p in t['params']}:
                    K=learning.INNER_STEPS[self.active['arm']]
                    require(K and t['sgd_done']<K and t['calls']==t['sgd_done']+1
                        and len(t['clips'])==t['calls'] and id(tensor) not in t['writes']
                        and kwargs.get('alpha')==-.001,'one clipped manual SGD per K phase')
                    if not t['writes']:self.ledger.begin('source_inner')
                    self.ledger.begin('source_inner_coordinates',tensor.numel())
                    value=saved[3](tensor,*args,**kwargs)
                    self.ledger.finish('source_inner_coordinates',tensor.numel());t['writes'].add(id(tensor))
                    if len(t['writes'])==len(t['params']):
                        self.ledger.finish('source_inner');t['sgd_done']+=1;t['writes']=set()
                    return value
                if id(tensor) in getattr(self,'optimizer_ids',()):require(optimizer_admitted,'direct omega mutation outside Adam')
            return saved[3](tensor,*args,**kwargs)
        def step(optimizer,*args,**kwargs):
            nonlocal optimizer_admitted
            require(self.active and self.active['kind'] in ('source','target'),'optimizer outside training')
            kind=self.active['kind'];params=tuple(p for group in optimizer.param_groups for p in group['params'])
            wanted=self.optimizer_ids if kind=='source' else tuple(id(p) for p in self.last_policy.parameters() if p.requires_grad)
            P=sum(p.numel() for p in params)
            require(tuple(map(id,params))==wanted and all(p.requires_grad for p in params)
                and P==self.profile['policy_parameters']==self.profile['generator_parameters'],'optimizer route/capacity')
            if kind=='source':require(self.source_ids==[t for t in science.SOURCES if t!=self.active['probe']]
                and len(self.task_rows)==4 and self.outer_clip is not None,'four checked identities before Adam')
            else:require(self.target_step<500,'target500 cap')
            key,coords=('source_outer','source_outer_coordinates') if kind=='source' else ('target_updates','target_update_coordinates')
            identity=dict(self.active)
            if kind=='target':identity['update']=self.target_step
            self.ledger.begin(key);self.ledger.begin(coords,P);self.progress('update_admitted',identity)
            optimizer_admitted=True
            try:value=saved[1](optimizer,*args,**kwargs)
            finally:optimizer_admitted=False
            self.ledger.finish(key);self.ledger.finish(coords,P);self.update_records+=1
            self.trace.append(dict(**identity,operation=key,coordinates=P));self.target_step+=int(kind=='target')
            self.progress('update_completed',identity)
            return value
        def backward(tensor,*args,**kwargs):
            nonlocal engine
            require(self.active and self.active['kind']=='target' and not engine,'backward only in target500')
            engine=True
            try:return saved[2](tensor,*args,**kwargs)
            finally:engine=False
        def engine_backward(*args,**kwargs):
            require(engine,'direct backward bypass denied')
            return self.ledger.call('target_backward',saved[4],*args,**kwargs)
        def extra(learner,values):
            t=self.temp;K=learning.INNER_STEPS[self.active['arm']]
            require(t and not t.get('pulled'),'norm only inside current source task')
            order=['query'] if K else ['support','query','task'];norms=t['norms']
            require(len(norms)<len(order),'extra norm denied')
            role=order[len(norms)]
            require(t['calls']==(1 if role=='support' else max(1,K)+1),'norm phase')
            P=sum(g.numel() for g in values);require(P==self.profile['policy_parameters'],'norm coordinates')
            self.ledger.begin('telemetry_norms');self.ledger.begin('telemetry_norm_coordinates',P)
            result=saved[6](learner,values);norms[role]=result
            self.ledger.finish('telemetry_norms');self.ledger.finish('telemetry_norm_coordinates',P)
            return result
        def clip(values,limit):
            t=self.temp;K=learning.INNER_STEPS[self.active['arm']]
            require(t and limit==1.,'fixed source clipping')
            support=not t.get('pulled')
            if support:require(K and len(t['clips'])==t['sgd_done'] and t['calls']==t['sgd_done']+1,'clip once before each SGD')
            else:require(len(self.task_rows)==4 and self.outer_clip is None,'outer clip once after four tasks')
            key='telemetry_support_clips' if support else 'telemetry_outer_clips'
            result=self.ledger.call(key,saved[7],values,limit)
            _,norm,scale=result
            require(math.isfinite(norm) and norm>=0 and 0<scale<=1.,'finite clipping observation')
            if support:t['clips'].append((norm,scale))
            else:self.outer_clip=(norm,scale)
            return result
        torch.autograd.grad,torch.optim.Adam.step,torch.Tensor.backward,torch.Tensor.add_,torch.autograd.backward=grad,step,backward,add,engine_backward
        learning.bc_loss_v3,learning.InnerHorizonLearner._extra_norm,learning.clip_with_telemetry=loss,extra,clip
        try:yield self
        finally:
            torch.autograd.grad,torch.optim.Adam.step,torch.Tensor.backward,torch.Tensor.add_,torch.autograd.backward=saved[:5]
            learning.bc_loss_v3,learning.InnerHorizonLearner._extra_norm,learning.clip_with_telemetry=saved[5:]


def contract(cfg):
    return dict(kind='inner_horizon_four_arm_train_execution_v1',science=pin(science.CONFIG),
        scientific_freeze=pin(science.FREEZE),train_caps=caps(cfg),declared_inputs=declared_inputs(cfg),
        fold_barrier='all9 source last200 before probe support hash/open; probe query always sealed',
        initialization='all4 exact initial tensors; independent storage; CPU identity target initializer',
        K5='same support minibatch reused5 times; only terminal query gradient; identity FO pullback',
        persistence='fsync per-update admitted/completed journal plus progress and source telemetry; final42 checkpoints',
        watchdog='experiments.libero_process_watchdog_v2.launch',
        training_and_cache_wall_seconds_max=cfg['runtime']['training_and_cache_wall_seconds_max'],
        independent_audit=dict(fresh_CPU=True,checkpoint_reads=42,HDF5_reads=0,initial_reads=0,
            model_forwards=0,gradients=0,updates=0,native_steps=0,source_numerics_reexecuted=False),
        preparation_only=True,real_launch_requires_explicit_instruction=True,automatic_retry=False,
        evaluation_bound=False,validation_unlocked=False,heldout_unlocked=False)


def authority(cfg):
    return dict(authority='Current user: K1/K5 scientific freeze, execution adaptation and training binding',
        preparation_only=True,real_training_started=False,real_launch_requires_next_explicit_command=True,
        science=pin(science.CONFIG),contract=pin(CONTRACT),probe_query_allowed=False,
        initial_bank_allowed=False,environment_allowed=False,validation_allowed=False,heldout_allowed=False)


def preflight(binding=BINDING):
    cfg,frozen=science.validate_freeze()
    require(Path(binding).resolve()==BINDING,'only current four-arm train binding')
    value=json.loads(BINDING.read_text())
    require(value['status']=='bound_inner_horizon_train_before_payload'
        and value['science']==pin(science.CONFIG) and value['scientific_freeze']==pin(science.FREEZE)
        and value['contract']==pin(CONTRACT) and json.loads(CONTRACT.read_text())==contract(cfg)
        and value['authorization']==pin(AUTH) and json.loads(AUTH.read_text())==authority(cfg),
        'new train binding/contract/authority changed')
    require(value['whitelist']==pin(science.EXEC_WHITELIST)
        and value['code_dependencies']==science.dependency_pins(science.EXEC_WHITELIST,phase='train'),
        'explicit training dependency closure changed')
    closure={r['path']:r['sha256'] for r in value['code_dependencies']}
    require({r['path']:r['sha256'] for r in frozen['dependencies']}.items()<=closure.items(),'scientific closure missing')
    require(value['declared_inputs']==declared_inputs(cfg) and value['payload_reads_before_binding']==0
        and value['payload_SHA_before_binding']==0,'premature research access')
    for item in value['validation']:
        require(Path(item['path']).parent==LOG and pin(item['path'])==item,'current validation changed')
    verify_validation(value['validation'])
    return cfg,value


def verify_validation(items):
    names={'tests.log','tests.xml','environment.log','verification.json','human-audit.json'}
    require({Path(x['path']).name for x in items}==names and len(items)==len(names),'exact validation evidence required')
    tree=ET.parse(LOG/'tests.xml').getroot()
    suites=[tree] if tree.tag=='testsuite' else list(tree.iter('testsuite'))
    tests=sum(int(row.attrib.get('tests',0)) for row in suites)
    require(tests>0 and all(sum(int(row.attrib.get(key,0)) for row in suites)==0
            for key in ['failures','errors','skipped']),'all bound tests must pass without skips')
    proof=json.loads((LOG/'verification.json').read_text())
    require(proof['status']=='passed_zero_research_inner_horizon_execution_validation'
        and proof['tested_components']==[pin(ROOT/n) for n in CODE+[TEST,DOC]],'tested code changed')
    require(all(proof[k]==0 for k in ['research_payload_reads','research_payload_SHA','real_updates','native_steps']),
        'zero research validation required')
    human=json.loads((LOG/'human-audit.json').read_text())
    require(human['status']==AUDIT_STATUS and human['pid']!=human['primary_pid']
        and human['source_checkpoint_count']==18 and human['target_checkpoint_count']==24
        and human['actual_operations']['source_outer']==3600
        and human['actual_operations']['source_data_gradients']==48000
        and human['actual_operations']['target_updates']==12000
        and human['decision']['passed'] is False and human['simulated_episode_count']==480,
        'full durable four-arm human flow/fresh audit required')
