"""C′-Matched training and closed-loop evaluation under the versioned scope."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_adam_reptile_heldout_recovery as replay
from experiments import libero_v3_cprime_matched_protocol as p
from experiments import run_libero_v3_adam_reptile_heldout as held
from experiments import run_libero_v3_adam_reptile_validation as prior
from experiments.libero_formal_execution import Ledger
from src.algorithms.libero_bc_fomaml_context_free_outer200 import clip_with_telemetry
from src.environments.libero_initial_state_reader import inspect_initial_bank_header, load_initial_state_rows

base, e = prior.base, replay.e
TRAIN_STATUS = 'complete_cprime_matched_training_pending_audit'
EVAL_STATUS = 'complete_cprime_matched_evaluation_pending_audit'


class TrainLedger(prior.BudgetLedger):
    def __init__(self, cfg):
        self.cfg = cfg
        Ledger.__init__(self,p.train_caps(),seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


class Admission:
    def __init__(self, cfg):
        self.cfg = cfg
        self.events = []
        self.cache_roles = set()
        self.prefix_matches = set()
        self.source_done = set()

    def admit(self, task, role):
        allowed = (task in p.SOURCES and role in p.val.ROLES) or (
            task in p.TASKS and role == 'meta_support' and self.source_done == set(p.SEEDS))
        p.require(type(task) is int and allowed and (task,role) not in self.cache_roles,
                  'candidate support sealed until all sources complete')
        self.cache_roles.add((task,role))
        self.events.append(dict(event='cache',task=task,role=role))

    def match(self, seed, signature, reference):
        p.require(seed in p.SEEDS and seed not in self.prefix_matches and signature == reference,
                  'step200 weight tensor SHA differs')
        self.prefix_matches.add(seed)
        self.events.append(dict(event='prefix200',seed=seed,final_hash=signature))

    def complete_source(self, seed, item):
        p.require(self.prefix_matches == set(p.SEEDS) and seed not in self.source_done
                  and item['path'] == str(p.checkpoint(self.cfg,(seed,p.ARMS[0])).resolve()),
                  'all three prefix checkpoints first')
        self.source_done.add(seed)
        self.events.append(dict(event='source_fsynced',seed=seed,checkpoint=item))


class TrainGate(prior.PayloadGate):
    def __init__(self, cfg, inputs, *, audit=False):
        prior.source_access.base.legacy.PayloadGate.__init__(self)
        self.audit,self.cache = audit,None
        p.require(set(inputs['sources']) == {str(t) for t in (*p.SOURCES,*p.TASKS)}, 'exact train datasets')
        self.sources = {str(Path(row['path']).resolve()):int(t) for t,row in inputs['sources'].items()}
        self.allowed = {str(Path(inputs['public_weights']['path']).resolve()):{'hash','load'}}
        for ident in [(s,p.ARMS[0]) for s in p.SEEDS] + p.identities():
            self.allowed[str(p.checkpoint(cfg,ident).resolve())] = {'hash','load'} if audit else {'write','hash'}

    def operation(self, path, kind):
        if self.sources.get(str(Path(path).resolve())) in p.TASKS and kind == 'hash':
            raise PermissionError('target support whole-container hash is sealed')
        return super().operation(path,kind)


class FeatureCache(held.FeatureCache):
    def __init__(self, *args, **kwargs):
        super().__init__(*args,**kwargs)
        roles = self.split['demonstration_indices_by_task_role']
        support = roles['spt_validation_spi']['adaptation_support']
        p.require(support == list(range(30)), 'fixed validation support')
        roles['spt_validation_spi'] = {'meta_support':support}
        self.verified.update(p.val.TASKS)


class LongFiveTaskBC(prior.alg.FiveTaskBC):
    def step(self, tasks, arm):
        if self.completed_updates < p.PREFIX:
            return super().step(tasks,arm)
        self._check_horizon(arm)
        p.require(tuple(t.spi.parameter_binding['task_id'] for t in tasks) == p.SOURCES
                  and self.completed_updates < p.OUTER, 'five-task outer2000 budget')
        values = [self.task_gradients(task,arm) for task in tasks]
        mean = tuple(sum(value[0][i] for value in values)/len(tasks) for i in range(len(self.route)))
        mean, norm, scale = clip_with_telemetry(mean,1.)
        self.optimizer.zero_grad(set_to_none=True)
        for (_,parameter),gradient in zip(self.route,mean):
            parameter.grad = gradient
        self.optimizer.step()
        self.completed_updates += 1
        return dict(data_gradient_calls=10,telemetry=dict(tasks=[v[1]['telemetry'] for v in values],
                    preclip_mean_gradient_norm=norm,outer_clipped=scale<1.))


def profile(cfg):
    return {**prior.real_profile(cfg),'name':p.READOUT}


def train_core(cfg, inputs, lineage, models, public, *, gate, ledger, device, cache_factory=FeatureCache):
    output = Path(cfg['output']) / 'train'
    output.mkdir(exist_ok=False)
    Path(cfg['checkpoints']).mkdir(exist_ok=False)
    base.fsync_directory(output.parent)
    base.fsync_directory(Path(cfg['checkpoints']).parent)
    access = Admission(cfg)
    expected = {row['seed']:row for row in lineage['prefixes']}
    expected_target = {(row['task'],row['seed']):row['batch_hash'] for row in lineage['targets']}
    prefixes, sources, targets = [], [], []
    with prior.source_access.observed_training(ledger) as mode:
        encoder = models['blank_policy'](p.SEEDS[0],public).to(device)
        frozen = prior.frozen_hash(encoder)
        loader = cache_factory(cfg,inputs,encoder.visual_encoder,gate,ledger)

        def load(task, role):
            with gate.cache_scope(access,task,role):
                arrays, record = loader.build(task,role)
            if task in p.SOURCES:
                p.require(record['cache_hash'] == lineage['source_cache_hashes'][f'{task}:{role}'],
                          'original source feature cache SHA differs')
            return {k:v.to(device) for k,v in arrays.items()}

        caches = {f'{t}:{r}':load(t,r) for t in p.SOURCES for r in p.val.ROLES}
        sizes = {key:len(value['actions']) for key,value in caches.items()}
        plans = {s:p.source_schedule(s,sizes) for s in p.SEEDS}
        learners = {}
        mode['phase'] = 'source'
        for seed in p.SEEDS:
            cohort = models['factory'](seed,public)
            prior.check_initial(cohort,models,frozen)
            candidate = cohort[p.stats.C]
            p.require(prior.tensor_hash(candidate.template.state_dict()) == expected[seed]['initial_hash'],
                      'original C′ initialization differs')
            learners[seed] = LongFiveTaskBC(candidate.to(device))

        def update(seed, index):
            learner = learners[seed]
            ids = plans[seed][index]
            batch_hash = base.json_hash(ids)
            if index < p.PREFIX:
                p.require(batch_hash == expected[seed]['batches'][index], 'original source batch differs')
            tasks = [prior.LiberoBCMetaTask(models['spis'][t],
                prior.batch(caches[f'{t}:meta_support'],ids[f'{t}:meta_support'],device),
                prior.batch(caches[f'{t}:meta_query'],ids[f'{t}:meta_query'],device)) for t in p.SOURCES]
            value = ledger.call('source_outer',ledger.call,'source_bc_outer',learner.step,tasks,p.stats.C)
            base.append_journal(output/f'source-{seed}.jsonl',dict(update=index+1,batch_sha256=batch_hash,
                                gradient_calls=value['data_gradient_calls'],
                                outer_clipped=value['telemetry']['outer_clipped']))

        for seed in p.SEEDS:
            for index in range(p.PREFIX):
                update(seed,index)
            signature = prior.tensor_hash(learners[seed].candidate.template.state_dict())
            access.match(seed,signature,expected[seed]['final_hash'])
            prefixes.append(dict(seed=seed,update=p.PREFIX,tensor_sha256=signature))
            base.durable_json(output/f'prefix-{seed}.json',prefixes[-1])
        p.require(access.prefix_matches == set(p.SEEDS), 'no continuation before all prefixes')
        origins = {}
        for seed in p.SEEDS:
            learner = learners[seed]
            for index in range(p.PREFIX,p.OUTER):
                update(seed,index)
            model = learner.candidate.to('cpu').template
            p.require(learner.completed_updates == p.OUTER and prior.frozen_hash(model) == frozen,'source endpoint')
            names = [n for n,_ in models['validate'](model)]
            identity = dict(seed=seed,arm=p.ARMS[0])
            value = prior.checkpoint_value(model,learner.optimizer,identity=identity,updates=p.OUTER,names=names,
                     initial_hash=expected[seed]['initial_hash'],initial_frozen=frozen)
            item = prior.save_checkpoint(p.checkpoint(cfg,(seed,p.ARMS[0])),value,gate,ledger,'source_checkpoints')
            sources.append(dict(**identity,checkpoint=item,final_hash=value['final_hash'],
                                journal=base.pin(output/f'source-{seed}.jsonl')))
            origins[seed] = (model,sources[-1])
            access.complete_source(seed,item)
            del value
        del caches,learners
        p.require(prior.frozen_hash(encoder) == frozen,'source encoder frozen')
        mode['phase'] = 'target'
        for task in p.TASKS:
            support = load(task,'meta_support')
            for seed in p.SEEDS:
                origin, ancestor = origins[seed]
                model = deepcopy(origin)
                before = prior.tensor_hash(model.state_dict())
                p.require(before == ancestor['final_hash'] and prior.frozen_hash(model) == frozen,'target initial signature')
                model.to(device).train()
                route = models['validate'](model)
                optimizer = torch.optim.Adam([v for _,v in route],**p.val.ADAM)
                plan = p.target_schedule(seed,len(support['actions']),task)
                batch_hash = base.json_hash(plan)
                p.require(batch_hash == expected_target[task,seed], 'audited target batch sequence differs')
                losses = [ledger.call('target_updates',prior.adam_step,model,route,optimizer,
                    prior.batch(support,indices['support'],device),learn=lambda fn:fn()) for indices in plan]
                identity = dict(probe=task,seed=seed,arm=p.ARMS[0])
                p.require(prior.frozen_hash(model) == frozen and prior.tensor_hash(origin.state_dict()) == before,
                          'target altered source or backbone')
                value = prior.checkpoint_value(model,optimizer,identity=identity,updates=500,
                    names=[n for n,_ in route],initial_hash=before,initial_frozen=frozen)
                item = prior.save_checkpoint(p.checkpoint(cfg,(task,seed,p.ARMS[0])),value,gate,ledger,'target_checkpoints')
                targets.append(dict(**identity,checkpoint=item,updates=500,initial_hash=before,frozen=frozen,
                                    source_checkpoint=ancestor['checkpoint'],batch_hash=batch_hash,losses=losses))
                del model,optimizer,value,route
            del support
        p.require(prior.frozen_hash(encoder) == frozen,'target encoder frozen')
    raw = dict(status=TRAIN_STATUS,profile=models['name'],prefixes=prefixes,sources=sources,targets=targets,
               caches=loader.records,events=access.events,ledger=ledger.snapshot(),denied_payloads=gate.denials,
               no_automatic_retry=True)
    base.durable_json(output/'training.json',raw)
    return raw


class EvalGate(e.base.PayloadGate):
    def __init__(self,cfg,targets,*,audit=False):
        super().__init__()
        self.allowed = {}
        p.require([(x['probe'],x['seed'],x['arm']) for x in targets] == p.identities(), 'audited checkpoint roster')
        for ident,row in zip(p.identities(),targets):
            path = str(p.checkpoint(cfg,ident).resolve())
            p.require(path == row['checkpoint']['path'],'bound checkpoint path')
            self.allowed[path] = {'hash','load'}
        for job in p.jobs():
            path = Path(cfg['output'])/'eval'/(job['episode_id']+'.npz')
            self.allowed[str(path.resolve())] = {'hash','load'} if audit else {'write','hash'}
        if not audit:
            for bank in cfg['initial_banks'].values():
                self.allowed[bank['path']] = {'load'}

    def operation(self,path,kind):
        p.require(kind in self.allowed.get(str(Path(path).resolve()),set()),'sealed evaluation payload')
        return super().operation(path,kind)


def initial_loader(cfg,gate,task):
    bank = cfg['initial_banks'][str(task)]
    indices = p.initial_indices(task)
    with gate.operation(bank['path'],'load'):
        if task in p.val.TASKS:
            header = inspect_initial_bank_header(bank['path'],bank)
            return load_initial_state_rows(bank['path'],{**bank,'pickle_header_sha256':header['pickle_header_sha256']},
                                           indices,authorized_indices=indices)
        return read_selected_heldout(bank,cfg['heldout_offsets'][str(task)],indices)


def read_selected_heldout(bank,receipt,indices):
    path = Path(bank['path'])
    start, length = receipt['selected_offset'], receipt['selected_utf8_bytes']
    p.require(indices == p.held.ROWS and receipt['bank_sha256_declared'] == bank['sha256']
              and path.stat().st_size == bank['size_bytes'] and type(start) is type(length) is int
              and 20*92*8 <= length <= 40*92*8 and start > 0 and start+length <= bank['size_bytes'],
              'trusted row20–39 offset mandatory')
    with path.open('rb',buffering=0) as handle:
        handle.seek(start)
        selected = handle.read(length)
    p.require(len(selected) == length,'truncated selected initial bytes')
    states = np.frombuffer(selected.decode('utf-8').encode('latin-1'),dtype='<f8').reshape(20,92).copy()
    old = receipt['selected_row_sha256']
    observed = {str(i):hashlib.sha256(row.tobytes()).hexdigest() for i,row in zip(indices,states)}
    p.require(observed == old and np.isfinite(states).all(),'selected initial row SHA differs')
    return states, dict(numeric_rows_decoded=list(indices),selected_row_sha256=observed,
        source_path=str(path),container_sha256=None,checksum_reads_entire_container_bytes=False,
        skipped_rows_numerically_decoded=[],skipped_rows_buffered=False,
        skipped_utf8_bytes=0,used_pickle_or_torch_deserialization=False)


def evaluate(cfg,targets,lineage,models,*,gate,ledger,device,adapter_factory):
    output = Path(cfg['output'])/'eval'
    output.mkdir(exist_ok=False)
    base.fsync_directory(output.parent)
    indexed = {(r['probe'],r['seed'],r['arm']):r for r in targets}
    jobs = p.jobs()
    references = {p.stats.pair_key(j):r for j,r in zip(jobs,lineage['reset_refs'])}
    p.require(len(references) == len(jobs) == 300,'300 existing reset receipts')
    rows, receipts = [], []

    def progress(pending=None):
        e.durable_json(output/'progress.json',dict(completed_episodes=len(rows),pending_episode=pending,
            reserved_in_flight_native_steps=305 if pending else 0,ledger=ledger.snapshot()),replace=True)

    with replay.original.zero_update_guard(), torch.no_grad():
        for task in p.TASKS:
            ledger.begin('numeric_rows',20)
            states,receipt = ledger.call('initial_reads',initial_loader,cfg,gate,task)
            ledger.finish('numeric_rows',20)
            receipts.append(dict(task=task,**receipt))
            # rollout uses a task-relative mapping from the frozen first index.
            # Jobs remain in their original public namespaces after the reset.
            first = p.initial_indices(task)[0]
            for seed in p.SEEDS:
                ident = (task,seed,p.ARMS[0])
                target = indexed[ident]
                item = target['checkpoint']
                e.base.checked_pin(gate,ledger,'checkpoint_sha',item)
                with gate.operation(item['path'],'load'):
                    cp = ledger.call('checkpoint_load',torch.load,item['path'],map_location='cpu',weights_only=True)
                replay.validate_checkpoint(cp,target)
                model = ledger.call('models',models['blank_policy'],seed,None).to(device)
                model.load_state_dict(cp['state_dict'],strict=True)
                model.eval()
                route = models['validate'](model)
                p.require([n for n,_ in route] == cp['parameter_names']
                          and sum(v.numel() for _,v in route) == models['policy_parameters'],'frozen route')
                before = ledger.call('weight_checks',e.tensor_hash,model.state_dict())
                frozen = ledger.call('frozen_checks',e.frozen_hash,model)
                p.require(before == cp['final_hash'] and frozen == target['frozen'],'evaluation checkpoint signature')
                native_adapter = ledger.call('adapters',adapter_factory,task,states)
                try:
                    with replay.original.evaluation_native_guard(native_adapter,ledger) as native:
                        for job in [r for r in jobs if replay.identity(r) == ident]:
                            p.require(ledger.counts['native_steps']['attempted']+305 <= 91500,'native episode budget')
                            progress(job['episode_id'])
                            normalized = dict(job,initial_state_index=job['initial_state_index']+20-first)
                            reset = {p.stats.pair_key(normalized):references[p.stats.pair_key(job)]}
                            arrays,row = replay.rollout(normalized,native_adapter,model,device,ledger,native,reset)
                            row.update(job)
                            row['archive'] = ledger.call('archive_writes',e.save_archive,
                                output/(job['episode_id']+'.npz'),arrays,gate)
                            row['checkpoint'] = item
                            e.append_journal(output/'episodes.jsonl',row)
                            rows.append(row)
                            ledger.begin('episodes')
                            ledger.finish('episodes')
                            progress()
                finally:
                    native_adapter.close()
                p.require(ledger.call('weight_checks',e.tensor_hash,model.state_dict()) == before
                          and ledger.call('frozen_checks',e.frozen_hash,model) == frozen,'evaluation changed weights')
                del model,cp
    replay.validate_rows(rows,jobs,output,indexed)
    raw = dict(status=EVAL_STATUS,profile=models['name'],rows=rows,initial_access=receipts,
               ledger=ledger.snapshot(),denied_payloads=gate.denials,no_automatic_retry=True)
    base.durable_json(output/'evaluation.json',raw)
    return raw
