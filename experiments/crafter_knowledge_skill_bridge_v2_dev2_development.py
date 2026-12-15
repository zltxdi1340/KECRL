"""Revised native support and qualification, for the future signed full entry."""
import os

from experiments import crafter_knowledge_skill_bridge_v2_execution as e
from experiments import crafter_knowledge_skill_bridge_v2_development as old
from experiments import crafter_knowledge_skill_bridge_v2_dev2_execution as x

p=x.p


def support(rows,budget,factory,ground,actors,*,end_to_end=False):
    examples,captures=[],[]
    for row in rows:
        p.require(row['role']==p.SUPPORT and (row['slot']=='chain')==end_to_end,'support role')
        goal='chain' if end_to_end else p.GOALS[row['slot']]
        episode,prefix=x.start_case(row,budget,factory,ground,actors,24 if end_to_end else 12)
        covered,history=x.handoff(row,episode.observations,episode.steps,prefix)
        offset=len(episode.steps)
        why,labels,stone=('handoff_unresolved',[],[])
        if covered:
            why,labels,stone=x.demonstration(episode,goal,support_labels=True)
        captures.append(dict(episode.receipt(),prefix=prefix,handoff_offset=offset,handoff_observed=covered,
                             direction_history=history,stone_handoffs=stone,status=why,labels=len(labels)))
        examples.extend(labels)
    return examples,captures


def qualification(rows,slot,actor,upstream,factory,ground,journal=None):
    p.require(len(rows)==48 and all(row['role']==p.QUALIFICATION and row['slot']==slot for row in rows),
              '48 frozen qualification identities')
    budget=e.Budget(journal)
    before=actor.parameter_sha256
    trials=[]
    for row in rows:
        limit=24 if slot=='chain' else 12
        episode,prefix=x.start_case(row,budget,factory,ground,upstream,limit)
        offset=len(episode.steps)
        covered,history=x.handoff(row,episode.observations,episode.steps,prefix)
        req=x.travel(episode,slot,actor,limit-offset) if covered else None
        reason=req['status'] if req else prefix['status'] if prefix else 'unresolved'
        if reason.endswith('contract') or reason=='life_terminated':
            status='contract_violation'
        elif not covered or reason in ('early_native_done','public_native_disagreement'):
            status='unresolved'
        else:
            status='success' if reason=='success' else 'failure'
        trials.append(dict(episode.receipt(),prefix=prefix,request=req,status=status,handoff_observed=covered,
                           handoff_offset=offset,direction_history=history))
    p.require(actor.unchanged() and all(a.unchanged() for a in upstream.values()),'frozen qualification')
    return dict(slot=slot,weights=actor.sha256,before=before,after=e.parameter_sha(actor.model),
                producer_pid=os.getpid(),trials=trials,assessment=e.verdict(trials),counts=budget.rows())


def unit(root,arm,view,rows,device,factory,ground,qualify,save_weight,journal=None):
    p.require(root in p.DEV_ROOTS and arm in p.ARMS and device in ('cpu','cuda:0'),'development unit')
    budget,bank=e.Budget(journal),e.SkillBank()
    actors,qualifications,cases,samples,optimizers={},{},{},{},[]
    old_before=[]
    direct=prior=old_actor=None
    retained=p.role_rows(rows,root,p.RETENTION)

    def fit(slot,batch,seed,initial=None,*,pooled=False):
        actor=e.fit(batch,seed,budget,device,steps=64 if pooled else 48,prior=initial,pooled=pooled)
        save_weight(actor)
        optimizers.append(dict(slot=slot,seed=seed,weights=actor.sha256,prior=initial.sha256 if initial else None,
                               update_kind='prior_update' if pooled else 'update',updates=64 if pooled else 48))
        return actor

    def certify(slot,actor):
        scheduled=p.role_rows(rows,root,p.QUALIFICATION,slot)
        prefix=next((row['upstream'] for row in scheduled if row['upstream']),None)
        upstream={prefix:actors[prefix]} if prefix in actors else {}
        value=qualify(root,arm,slot,actor,upstream,scheduled)
        p.require(type(value['producer_pid']) is int and value['producer_pid']>0
                  and value['producer_pid']!=os.getpid() and value['weights']==actor.sha256
                  and [a['scene_id'] for a in value['trials']]==[a['scene_id'] for a in scheduled],
                  'independent qualification roster')
        for row in value['counts']:
            p.require(row['role']==p.QUALIFICATION and row['kind'] in ('trial','step','construct','reset','rebuild'),
                      'qualification physical counters only')
            budget.add(row['role'],row['kind'],row['count'])
        qualifications[slot]=value
        return value

    if arm=='A':
        scheduled=p.role_rows(rows,root,p.SUPPORT,'chain')
        p.require(len(scheduled)==32,'frozen A support')
        cases['chain']=[]
        for block in range(4):
            rows_in_block=[row for row in scheduled if row['batch']==block]
            p.require(len(rows_in_block)==8,'eight fixed A support identities per update block')
            batch,receipts=support(rows_in_block,budget,factory,ground,{},end_to_end=True)
            cases['chain'].extend(receipts)
            if batch:
                direct=fit('chain',batch,root+701,direct)
                optimizers[-1]['block']=block
            if block==0:
                old_before=old.retention(retained,direct,budget,factory,ground)
        if direct is not None:
            result=certify('chain',direct)
            p.require(result['assessment']==e.verdict(result['trials']) and
                      result['before']==result['after']==direct.parameter_sha256,'A qualification lineage')
            if result['assessment']['status']!='passed':
                direct=None
    else:
        for i,slot in enumerate(p.SLOTS):
            batch,cases[slot]=support(p.role_rows(rows,root,p.SUPPORT,slot),budget,factory,ground,actors)
            samples[slot]=batch
            reuse=arm=='D' and slot=='wood_refill' and old_actor is not None
            if reuse or batch:
                actor=old_actor if reuse else fit(slot,batch,root+701+i,prior if slot=='stone_far' else None)
                actors[slot]=actor
                result=certify(slot,actor)
                bank.register(slot,actor,result,old_slot='wood_open' if reuse else None)
            if slot=='wood_open':
                old_actor=bank.entries.get('wood_open',(None,None))[1]
                old_before=old.retention(retained,old_actor,budget,factory,ground)
            if arm=='D' and slot=='wood_second' and samples['wood_open'] and batch:
                prior=fit(slot,samples['wood_open']+batch,root+701,pooled=True)
    after=old.retention(retained,direct if arm=='A' else old_actor,budget,factory,ground)
    terminals=[e.composition(row,arm,view,bank,direct,budget,factory,ground)
               for row in p.role_rows(rows,root,p.COMPOSITION)]
    return dict(root=root,arm=arm,producer_pid=os.getpid(),costs=budget.rows(),support=cases,
                qualifications=qualifications,registered={k:dict(sha256=a.sha256,module_id=m.module_id)
                    for k,(m,a) in bank.entries.items()},extensions=sorted(bank.extensions),
                direct=direct.sha256 if direct else None,optimizer=optimizers,
                retention=dict(before=old_before,after=after),terminal=terminals)
