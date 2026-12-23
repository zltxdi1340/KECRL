"""Dev4: same cold training, with one qualify-or-adapt intervention."""
import os

from experiments import crafter_knowledge_skill_bridge_v2_dev2_development as base

p,e,x,old = base.p,base.e,base.x,base.old
support,qualification = base.support,base.qualification


def qualify_or_adapt(old_actor, samples, fit, certify, bank):
    """Run and charge the old Policy's independent probe before any adaptation."""
    probe = certify(old_actor, 'reuse')
    passed = bank.register('wood_refill', old_actor, probe, old_slot='wood_open')
    if passed is not None:
        return old_actor, probe, probe
    if not samples:
        return None, None, probe
    fresh = fit()
    result = certify(fresh, 'final')
    bank.register('wood_refill', fresh, result)
    return fresh, result, probe


def unit(root,arm,view,rows,device,factory,ground,qualify,save_weight,journal=None):
    p.require(root in p.DEV_ROOTS and arm in p.ARMS and device in ('cpu','cuda:0'),'development unit')
    budget,bank=e.Budget(journal),e.SkillBank()
    actors,qualifications,cases,samples,optimizers={},{},{},{},[]
    old_before=[]
    direct=old_actor=None
    reuse_probe=None
    retained=p.role_rows(rows,root,p.RETENTION)

    def fit(slot,batch,seed,initial=None):
        actor=e.fit(batch,seed,budget,device,steps=48,prior=initial)
        save_weight(actor)
        optimizers.append(dict(slot=slot,seed=seed,weights=actor.sha256,prior=initial.sha256 if initial else None,
                               update_kind='update',updates=48))
        return actor

    def certify(slot,actor,*,attempt="final"):
        scheduled=p.role_rows(rows,root,p.QUALIFICATION,slot)
        prefix=next((row['upstream'] for row in scheduled if row['upstream']),None)
        upstream={prefix:actors[prefix]} if prefix in actors else {}
        value=qualify(root,arm,slot,actor,upstream,scheduled,attempt=attempt)
        p.require(type(value['producer_pid']) is int and value['producer_pid']>0
                  and value['producer_pid']!=os.getpid() and value['weights']==actor.sha256
                  and [a['scene_id'] for a in value['trials']]==[a['scene_id'] for a in scheduled],
                  'independent qualification roster')
        for row in value['counts']:
            p.require(row['role']==p.QUALIFICATION and row['kind'] in ('trial','step','construct','reset','rebuild'),
                      'qualification physical counters only')
            budget.add(row['role'],row['kind'],row['count'])
        if attempt == "final":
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
            if arm == 'D' and slot == 'wood_refill' and old_actor is not None:
                actor, result, reuse_probe = qualify_or_adapt(
                    old_actor, batch, lambda: fit(slot,batch,root+701+i),
                    lambda candidate, attempt: certify(slot,candidate,attempt=attempt), bank)
                if actor is not None:
                    actors[slot], qualifications[slot] = actor, result
            elif batch:
                actor=fit(slot,batch,root+701+i)
                actors[slot]=actor
                result=certify(slot,actor)
                bank.register(slot,actor,result)
            if slot=='wood_open':
                old_actor=bank.entries.get('wood_open',(None,None))[1]
                old_before=old.retention(retained,old_actor,budget,factory,ground)
    after=old.retention(retained,direct if arm=='A' else old_actor,budget,factory,ground)
    terminals=[e.composition(row,arm,view,bank,direct,budget,factory,ground)
               for row in p.role_rows(rows,root,p.COMPOSITION)]
    return dict(root=root,arm=arm,producer_pid=os.getpid(),costs=budget.rows(),support=cases,
                qualifications=qualifications,registered={k:dict(sha256=a.sha256,module_id=m.module_id)
                    for k,(m,a) in bank.entries.items()},extensions=sorted(bank.extensions),
                direct=direct.sha256 if direct else None,optimizer=optimizers,
                retention=dict(before=old_before,after=after),terminal=terminals,reuse_probe=reuse_probe)
