"""Four-arm validation rollout and independent archive audit."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_inner_horizon_evaluation as e
from experiments import libero_v3_adam_reptile_validation_protocol as p
from experiments import run_libero_v3_adam_reptile_validation as train
from experiments.audit_libero_v3_source_abc import Checks,read_episode
from experiments.audit_libero_flip_replay import independent_summary
from experiments.run_libero_v3_source_abc import evaluation_native_guard,predict
from experiments.libero_action_component_audit_execution import zero_update_guard
from src.environments.libero_initial_state_reader import inspect_initial_bank_header,load_initial_state_rows

STATUS='complete_adam_reptile_validation_480_pending_audit'
AUDIT_STATUS='passed_independent_adam_reptile_validation_480'


class PayloadGate(e.base.PayloadGate):
    def __init__(self,cfg,lineage,*,audit=False):
        super().__init__()
        p.require(set(cfg['initial_banks'])=={'2','6'} and lineage['jobs']==p.jobs(),'validation banks/jobs only')
        p.require([tuple(row[k] for k in ('probe','seed','arm')) for row in lineage['targets']]
                  ==train.identities('target'),'exact 24 validation checkpoint identities')
        self.allowed={}
        for row in lineage['targets']:
            ident=tuple(row[k] for k in ('probe','seed','arm'))
            path=train.checkpoint_path(cfg,'target',ident).resolve()
            p.require(row['checkpoint']['path']==str(path),'binding checkpoint path')
            self.allowed[str(path)]={'hash','load'}
        if not audit:
            for item in cfg['initial_banks'].values():
                self.allowed[str(Path(item['path']).resolve())]={'load'}
        for job in lineage['jobs']:
            path=Path(cfg['output'])/'eval'/(job['episode_id']+'.npz')
            self.allowed[str(path.resolve())]={'hash','load'} if audit else {'write','hash'}

    def operation(self,path,kind):
        p.require(kind in self.allowed.get(str(Path(path).resolve()),set()),'sealed evaluation payload')
        return super().operation(path,kind)


def load_bank(cfg,gate,task):
    p.require(type(task) is int and task in p.TASKS,'only task2/6 initial banks')
    item=cfg['initial_banks'][str(task)]
    with gate.operation(item['path'],'load'):
        head=inspect_initial_bank_header(item['path'],item)
        return load_initial_state_rows(item['path'],{**item,'pickle_header_sha256':head['pickle_header_sha256']},
                                       list(range(20)),authorized_indices=list(range(20)))


def independent_decision(rows):
    cells=defaultdict(dict)
    for row in rows:
        key=(row['probe_task'],row['seed'],row['initial_state_index'])
        arm=row['arm']
        p.require(arm in p.ARMS and arm not in cells[key] and type(row['success']) is bool,'unique typed outcome')
        cells[key][arm]=int(row['success'])
    p.require(set(cells)=={(t,s,i) for t in (2,6) for s in p.SEEDS for i in range(20)}
              and all(set(x)==set(p.ARMS) for x in cells.values()),'complete validation matrix')
    totals={a:sum(x[a] for x in cells.values()) for a in p.ARMS}
    comparisons={}
    for candidate in (p.R,p.W):
        comparisons[candidate]={}
        for comparator in (p.A,p.C):
            seed_deltas={str(s):0 for s in p.SEEDS}
            task_deltas={'2':0,'6':0}
            wins,losses=0,0
            for (t,s,_),x in cells.items():
                delta=x[candidate]-x[comparator]
                seed_deltas[str(s)]+=delta
                task_deltas[str(t)]+=delta
                wins+=int(delta==1)
                losses+=int(delta==-1)
            passed=(wins-losses>=6 and all(x>=0 for x in seed_deltas.values())
                    and len([x for x in seed_deltas.values() if x>0])>=2
                    and all(x>=-3 for x in task_deltas.values()))
            comparisons[candidate][comparator]=dict(net=wins-losses,per_seed=seed_deltas,per_task=task_deltas,
                                                    wins=wins,losses=losses,passed=passed)
    passing=[a for a in (p.R,p.W) if all(x['passed'] for x in comparisons[a].values())]
    return dict(passed=bool(passing),passing_candidates=passing,successes=totals,comparisons=comparisons,
                primary_passed=p.R in passing,denominator_per_arm=120,heldout_authorized=False,
                qualification_authorized=False)


def run_core(cfg,lineage,profile,*,gate,ledger,device,initial_loader,adapter_factory):
    output=Path(cfg['output'])/'eval';output.mkdir(parents=True,exist_ok=False);e.fsync_directory(output.parent)
    rows=[];receipts=[];banks={};reset_refs={}
    def progress(pending=None):
        e.durable_json(output/'progress.json',dict(status='episode_admitted' if pending else 'completed_episode_boundary',
            completed_episodes=len(rows),last_episode=rows[-1]['episode_id'] if rows else None,pending_episode=pending,
            reserved_in_flight_native_steps=305 if pending else 0,completed_ledger=ledger.snapshot(),no_automatic_retry=True),replace=True)
    try:
        with zero_update_guard(),torch.no_grad():
            for task in p.TASKS:
                ledger.begin('initial_reads');ledger.begin('numeric_rows',20)
                banks[task],receipt=initial_loader(task)
                e.require(len(banks[task])==20 and receipt['numeric_rows_decoded']==list(range(20))
                    and receipt['source_path']==cfg['initial_banks'][str(task)]['path']
                    and receipt['container_sha256']==cfg['initial_banks'][str(task)]['sha256']
                    and receipt['skipped_rows_numerically_decoded']==[] and receipt['used_pickle_or_torch_deserialization'] is False,'validation initial rows0..19 only')
                ledger.finish('initial_reads');ledger.finish('numeric_rows',20);receipts.append(dict(probe=task,**receipt))
            for target in lineage['targets']:
                probe,seed,arm=(target[k] for k in ['probe','seed','arm']);item=target['checkpoint']
                e.base.checked_pin(gate,ledger,'checkpoint_sha',item)
                with gate.operation(item['path'],'load'):cp=ledger.call('checkpoint_load',torch.load,item['path'],map_location='cpu',weights_only=True)
                e.require(cp['identity']==dict(probe=probe,seed=seed,arm=arm) and cp['updates']==500
                    and cp['initial_hash']==target['initial_hash'] and cp['initial_frozen']==target['frozen'],'audited last500 provenance')
                model=ledger.call('models',profile['blank_policy'],seed,None).to(device);model.load_state_dict(cp['state_dict'],strict=True);model.eval()
                route=profile['validate'](model)
                e.require([n for n,p in route]==cp['parameter_names'] and sum(p.numel() for n,p in route)==profile['policy_parameters'],'same parameter route/capacity')
                before=ledger.call('weight_checks',e.tensor_hash,model.state_dict());frozen=ledger.call('frozen_checks',e.frozen_hash,model)
                e.require(before==cp['final_hash'] and frozen==cp['initial_frozen'],'checkpoint tensor/frozen signatures')
                adapter=ledger.call('adapters',adapter_factory,probe,banks[probe])
                try:
                    with evaluation_native_guard(adapter,ledger) as native:
                        for job in [r for r in lineage['jobs'] if (r['probe_task'],r['seed'],r['arm'])==(probe,seed,arm)]:
                            e.require(ledger.counts['native_steps']['attempted']+305<=cfg['native_steps_max'],'whole episode reservation exceeds cap')
                            progress(job['episode_id']);native.update(resetting=True,zeros=0)
                            obs,info=ledger.call('resets',adapter.reset,initial_state_index=job['initial_state_index']);native['resetting']=False
                            e.require(native['zeros']==5 and info['step_count']==0 and not info['success'],'reset bookkeeping')
                            summary=ledger.call('observations',e.base.observation_summary,obs);key=(probe,seed,job['initial_state_index'])
                            if key in reset_refs:e.require(summary==reset_refs[key],'all4 arm reset differs; strict zero tolerance')
                            else:reset_refs[key]=summary
                            observations={k:[obs[k].copy()] for k in e.base.SHAPES};summaries=[summary]
                            actions=[];rewards=[];terms=[];truncs=[]
                            for step in range(300):
                                action=predict(model,obs,device,ledger);ledger.begin('policy_actions');native['pending']=action.copy()
                                obs,reward,terminated,truncated,info=adapter.step(action);ledger.finish('policy_actions')
                                e.require(native['pending'] is None and type(terminated) is type(truncated) is bool
                                    and np.isfinite(reward) and info['step_count']==step+1 and info['success'] is terminated
                                    and not (terminated and truncated),'native endpoint agreement')
                                summary=ledger.call('observations',e.base.observation_summary,obs);summaries.append(summary)
                                for k in e.base.SHAPES:observations[k].append(obs[k].copy())
                                actions.append(action);rewards.append(reward);terms.append(terminated);truncs.append(truncated)
                                if terminated or truncated:break
                            e.require(terminated or (truncated and len(actions)==300),'complete success or horizon300 timeout required')
                            arrays={k:np.stack(v) for k,v in observations.items()}
                            arrays.update(actions=np.array(actions,np.float32),rewards=np.array(rewards,np.float64),
                                terminated=np.array(terms,bool),truncated=np.array(truncs,bool))
                            archive=ledger.call('archive_writes',e.save_archive,output/(job['episode_id']+'.npz'),arrays,gate)
                            row=dict(**job,success=terminated,terminal_step=len(actions),reset=summaries[0],terminal=summary,
                                observation_sequence_sha256=e.json_hash(summaries),archive=archive,checkpoint=item,reset_zero_steps=5)
                            e.append_journal(output/'episodes.jsonl',row);rows.append(row)
                            ledger.begin('episodes');ledger.finish('episodes');progress()
                finally:adapter.close()
                e.require(ledger.call('weight_checks',e.tensor_hash,model.state_dict())==before
                    and ledger.call('frozen_checks',e.frozen_hash,model)==frozen,'evaluation changed weights')
                profile['validate'](model);del model,cp
            decision=p.decision(rows)
            result=dict(status=STATUS,profile=profile['name'],rows=rows,decision=decision,initial_access=receipts,
                ledger=ledger.snapshot(),payload_events=gate.events,denied_payloads=gate.denials,no_automatic_retry=True)
            e.durable_json(output/'evaluation.json',result);progress();return result
    except BaseException as error:
        e.durable_json(output/'stopped.json',dict(status='stopped_context_free_eval_no_retry',error=repr(error),
            rows=rows,ledger=ledger.snapshot(),payload_events=gate.events,denied_payloads=gate.denials));raise

def audit_core(cfg,lineage,raw,*,gate,expected_profile,expected_parameters=1499144):
    c=Checks();c.equal(raw['status'],STATUS,'complete480 required');c.equal(raw['profile'],expected_profile,'policy profile')
    c.equal(raw['no_automatic_retry'],True,'no retry');rows=raw['rows'];c.equal(len(rows),480,'exact480 archives')
    c.equal(lineage['jobs'],p.jobs(),'frozen job sequence')
    targets={(r['probe'],r['seed'],r['arm']):r for r in lineage['targets']}
    c.equal(list(targets),[(t,s,a) for t in p.TASKS for s in p.SEEDS for a in p.ARMS],'exact24 checkpoint identities')
    resets={};actions=0;frames=0
    for row,job in zip(rows,lineage['jobs']):
        for key,value in job.items():c.require(row[key]==value and type(row[key]) is type(value),'typed episode identity/order')
        c.require(type(row['success']) is bool and type(row['terminal_step']) is int and 1<=row['terminal_step']<=300,'endpoint types')
        c.equal(row['checkpoint'],targets[(row['probe_task'],row['seed'],row['arm'])]['checkpoint'],'audited target only')
        c.equal(row['reset_zero_steps'],5,'stabilization count')
        arrays=read_episode(row['archive'],gate);n=row['terminal_step'];actions+=n;frames+=n+1
        for key,shape in e.base.SHAPES.items():
            c.require(arrays[key].shape==(n+1,*shape) and arrays[key].dtype==(np.uint8 if key.endswith('rgb') else np.float32)
                and np.isfinite(arrays[key]).all(),'public observation array')
        c.require(arrays['actions'].shape==(n,7) and arrays['actions'].dtype==np.float32
            and np.isfinite(arrays['actions']).all() and np.abs(arrays['actions']).max()<=1,'action schema')
        c.require(arrays['rewards'].shape==(n,) and arrays['rewards'].dtype==np.float64 and np.isfinite(arrays['rewards']).all(),'reward schema')
        for key in ['terminated','truncated']:
            c.require(arrays[key].shape==(n,) and arrays[key].dtype==bool and not arrays[key][:-1].any(),'no work after done')
        c.equal(bool(arrays['terminated'][-1]),row['success'],'native success');c.equal(bool(arrays['truncated'][-1]),not row['success'],'native timeout')
        if not row['success']:c.equal(n,300,'full300 timeout')
        summaries=[]
        for i in range(n+1):
            value=independent_summary({key:arrays[key][i] for key in e.base.SHAPES})
            summaries.append({k:value[k] for k in ['observation_sha256','component_sha256']})
        c.equal(summaries[0],row['reset'],'independent reset');c.equal(summaries[-1],row['terminal'],'independent endpoint')
        c.equal(e.json_hash(summaries),row['observation_sequence_sha256'],'every frame digest')
        key=(row['probe_task'],row['seed'],row['initial_state_index'])
        if key in resets:c.equal(summaries[0],resets[key],'all4 strict reset pairing')
        else:resets[key]=summaries[0]
    checkpoints=[]
    for target in lineage['targets']:
        item=target['checkpoint']
        with gate.operation(item['path'],'hash'):c.equal(e.pin(item['path']),item,'checkpoint SHA unchanged')
        with gate.operation(item['path'],'load'):cp=torch.load(item['path'],map_location='cpu',weights_only=True)
        c.equal(cp['identity'],{k:target[k] for k in ['probe','seed','arm']},'checkpoint identity');c.equal(cp['updates'],500,'last500 only')
        c.equal(cp['initial_hash'],target['initial_hash'],'training initialization provenance');c.equal(cp['initial_frozen'],target['frozen'],'training frozen provenance')
        names=cp['parameter_names'];state=cp['state_dict']
        c.equal(len(names),len(set(names)),'unique trainable names');c.require(set(names)<=set(state),'trainable state coverage')
        c.equal(sum(state[name].numel() for name in names),expected_parameters,'same parameter capacity')
        for name,value in state.items():
            c.require(torch.is_tensor(value) and bool(torch.isfinite(value).all()),'finite checkpoint state')
            if name in names:c.equal(value.dtype,torch.float32,'FP32 parameters')
        state_hash=e.tensor_hash(state);frozen=e.tensor_hash({k:v for k,v in state.items() if k not in set(names)})
        c.equal(state_hash,cp['final_hash'],'complete state signature');c.equal(frozen,target['frozen'],'backbone/buffer signature')
        checkpoints.append(dict(checkpoint=item,state_sha256=state_hash,frozen_sha256=frozen))
        del cp,state
    c.equal([r['probe'] for r in raw['initial_access']],list(p.TASKS),'only2 validation initial banks')
    for row in raw['initial_access']:
        c.equal(row['numeric_rows_decoded'],list(range(20)),'only source0..19')
        c.equal(row['skipped_rows_numerically_decoded'],[],'no sealed row decoding')
        c.equal(row['used_pickle_or_torch_deserialization'],False,'selective initial reader')
        bank=cfg['initial_banks'][str(row['probe'])]
        c.equal(row['source_path'],bank['path'],'bound source initial path')
        c.equal(row['container_sha256'],bank['sha256'],'bound source initial SHA')
        c.equal(row['global_to_local_index'],{str(i):i for i in range(20)},'original initial namespace')
        c.require(not row['skipped_rows_buffered'],'no sealed row buffered')
        c.equal(set(row['selected_row_sha256']),{str(i) for i in range(20)},'exact selected row digests')
    expected=dict(models=24,checkpoint_sha=24,checkpoint_load=24,weight_checks=48,frozen_checks=48,adapters=24,
        resets=480,episodes=480,archive_writes=480,stabilization_steps=2400,native_steps=actions+2400,
        policy_forward=actions,policy_actions=actions,frozen_encoder=2*actions,spatial_readout=2*actions,
        observations=actions+480,initial_reads=2,numeric_rows=40,hdf5_reads=0,backwards=0,optimizer_updates=0,extra_render_calls=0,sealed_role_reads=0)
    ledger=raw['ledger'];c.equal(ledger['caps'],e.caps(cfg),'frozen caps');c.equal(set(ledger['counts']),set(expected),'all counters')
    for key,want in expected.items():
        counter=ledger['counts'][key]
        c.require(set(counter)=={'attempted','completed'} and all(type(v) is int for v in counter.values()),'typed counters')
        c.equal(counter,dict(attempted=want,completed=want),'actual call count '+key);c.require(want<=ledger['caps'][key],'hard cap '+key)
    c.require(0<=ledger['elapsed_seconds']<=cfg['runtime']['closed_loop_wall_seconds_max'],'wall cap')
    c.equal(raw['denied_payloads'],[],'no bypass attempt');decision=independent_decision(rows);c.equal(raw['decision'],decision,'independent paired gate')
    return dict(status=AUDIT_STATUS,checks=c.count,episodes=480,public_frames_checked=frames,
        decision=decision,actual_operations=expected,checkpoint_reads=24,archive_reads=480,checkpoints=checkpoints,
        HDF5_reads=0,initial_bank_reads=0,model_forwards=0,gradients=0,optimizer_updates=0,native_steps=0,
        validation_authorized=False,heldout_authorized=False,qualification_authorized=False)

