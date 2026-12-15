"""Development unit orchestration. Native start authority is installed separately."""
from collections import Counter
from datetime import datetime, timezone
import os
import subprocess

from experiments import crafter_knowledge_skill_bridge_v2_protocol as p
from experiments import crafter_knowledge_skill_bridge_v2_execution as e


def gpu_snapshot(run=subprocess.check_output):
    uuid = ['nvidia-smi','-i',p.UUID]
    line = run(uuid+['--query-gpu=index,uuid,memory.used,memory.free,utilization.gpu',
                    '--format=csv,noheader,nounits'],text=True).strip()
    fields = [value.strip() for value in line.split(',')]
    p.require(len(fields)==5, 'single GPU0 snapshot required')
    index,name,used,free,utilization = fields
    apps = run(uuid+['--query-compute-apps=pid,gpu_uuid','--format=csv,noheader,nounits'],text=True)
    pids = []
    for row in apps.splitlines():
        if row.strip():
            pid,device = (value.strip() for value in row.split(','))
            p.require(device == p.UUID and int(pid)>0, 'GPU0 compute process snapshot')
            pids.append(int(pid))
    return dict(index=int(index),uuid=name,used_mib=int(used),free_mib=int(free),
                utilization_pct=int(utilization),compute_pids=pids,utc=datetime.now(timezone.utc).isoformat())


def gpu_admitted(snapshot):
    fields = ('index','used_mib','free_mib')
    return (all(type(snapshot.get(key)) is int for key in fields) and snapshot['index']==0
            and snapshot.get('uuid')==p.UUID and 0 <= snapshot['used_mib'] <= 40_000
            and snapshot['free_mib'] >= 8192)


def initialize_case(row,budget,factory,ground,actors,limit):
    episode = e.ActiveEpisode.open(row,budget,factory,ground,limit)
    predecessor = row['upstream']
    if predecessor is None:
        return episode,None,True
    actor = actors.get(predecessor)
    if actor is None:
        return episode,None,False
    prefix = e.travel(episode,predecessor,actor,6)
    return episode,prefix,prefix['status']=='success'


def handoff_observed(row,episode):
    state = episode.state
    if not e.start_supported(row['slot'],state):
        return False
    if row['upstream'] is None:
        return True
    goal = p.GOALS[row['slot']]
    if state['heading'] not in range(4):
        return False
    if goal in e.CRAFT:
        return not e.public.near_table(e.tiles(state))
    return True


def support(rows,budget,factory,ground,actors,*,end_to_end=False):
    """Only the support role can call the reference to produce supervised labels."""
    examples, captures = [], []
    for row in rows:
        p.require(row['role']==p.SUPPORT,'teacher confined to support labels')
        stage = dict(row,upstream=None) if end_to_end else row
        episode,prefix,reached = initialize_case(stage,budget,factory,ground,actors,12)
        goal = 'chain' if end_to_end else p.GOALS[row['slot']]
        covered = reached and (end_to_end or handoff_observed(row,episode))
        offset = len(episode.steps)
        labels = []
        reason = 'handoff_unresolved'
        if covered:
            item = 'stone_pickaxe' if goal=='chain' else goal
            initial = episode.state['inventory'][item]
            achieved = episode.steps[-1]['achievement'][item] if episode.steps else 0
            reason = 'module_deadline'
            for _ in range(12-offset):
                state = episode.state
                observation = e.public.Public(None,state['inventory'])
                label = e.public.teacher(observation,e.tiles(state),goal,state['heading'])
                if label is None:
                    reason = 'unobservable'
                    break
                rejected = episode.advance(label,goal,None,None)
                if rejected:
                    reason = rejected
                    break
                labels.append((e.features(state,goal),label))
                if episode.state['inventory'][item] > initial:
                    reason = ('success' if episode.steps[-1]['achievement'][item]>achieved
                              else 'public_native_disagreement')
                    break
                if episode.steps[-1]['done']:
                    reason = 'episode_done'
                    break
        if reason=='success':
            examples.extend(labels)
        captures.append(dict(episode.receipt(),prefix=prefix,handoff_offset=offset,handoff_observed=covered,
                             status=reason,labels=len(labels) if reason=='success' else 0))
    return examples,captures


def qualification(rows,slot,actor,upstream,factory,ground,journal=None):
    p.require(bool(rows) and all(row['role']==p.QUALIFICATION and row['slot']==slot for row in rows),
              'independent qualification role')
    budget = e.Budget(journal)
    trials = []
    before = actor.parameter_sha256
    for row in rows:
        limit = 24 if slot=='chain' else 12
        episode,prefix,reached = initialize_case(row,budget,factory,ground,upstream,limit)
        offset = len(episode.steps)
        covered = reached and handoff_observed(row,episode)
        request = e.travel(episode,slot,actor,limit-offset) if covered else None
        end = request['status'] if request else prefix['status'] if prefix else 'unresolved'
        if end.endswith('contract'):
            status = 'contract_violation'
        elif not covered or end=='public_native_disagreement':
            status = 'unresolved'
        else:
            status = 'success' if end=='success' else 'failure'
        trials.append(dict(episode.receipt(),prefix=prefix,request=request,status=status,handoff_observed=covered,
                           handoff_offset=offset))
    p.require(actor.unchanged() and all(a.unchanged() for a in upstream.values()), 'qualification changed weights')
    return dict(slot=slot,weights=actor.sha256,before=before,after=e.parameter_sha(actor.model),
                producer_pid=os.getpid(),trials=trials,assessment=e.verdict(trials),counts=budget.rows())


def retention(rows,actor,budget,factory,ground):
    out = []
    for row in rows:
        episode = e.ActiveEpisode.open(row,budget,factory,ground,12)
        req = e.travel(episode,'wood_open',actor,12) if actor else None
        out.append(dict(episode.receipt(),request=req,success=bool(req and req['status']=='success')))
    return out


def handoff_coverage(support_cases,qualifications):
    counts = Counter()
    for slot,cases in support_cases.items():
        for case in cases:
            if (case['handoff_observed'] and case['status']=='success'
                    and (slot=='wood_open' or case['handoff_offset']>0)):
                counts[p.SUPPORT,slot,case['preset_heading']]+=1
    for slot,doc in qualifications.items():
        for case in doc['trials']:
            if (case['handoff_observed'] and case['status'] in ('success','failure')
                    and (slot in ('wood_open','chain') or case['handoff_offset']>0)):
                counts[p.QUALIFICATION,slot,case['preset_heading']]+=1
    return counts


def unit(root,arm,view,rows,device,factory,ground,qualify,save_weight,journal=None):
    """Run the live unit with one separately supplied process-isolated qualification dispatcher."""
    p.require(root in p.DEV_ROOTS and arm in p.ARMS and device in ('cpu','cuda:0'), 'unit scope')
    budget,bank = e.Budget(journal),e.SkillBank()
    actors,qualifications,support_cases,samples,optimizers = {},{},{},{},[]
    old_before = []
    old = direct = prior = None
    retained = p.role_rows(rows,root,p.RETENTION)

    def train(batch,seed,initial=None,*,pooled=False):
        actor = e.fit(batch,seed,budget,device,steps=64 if pooled else 48,prior=initial,pooled=pooled)
        save_weight(actor)
        optimizers.append(dict(slot=current,seed=seed,weights=actor.sha256,prior=initial.sha256 if initial else None,
                               update_kind='prior_update' if pooled else 'update',updates=64 if pooled else 48))
        return actor

    def certify(slot,actor):
        prefix_slot = next((row['upstream'] for row in qualification_rows if row['upstream']),None)
        upstream = {prefix_slot:actors[prefix_slot]} if prefix_slot in actors else {}
        receipt = qualify(root,arm,slot,actor,upstream,qualification_rows)
        p.require(type(receipt['producer_pid']) is int and receipt['producer_pid']>0
                  and receipt['producer_pid']!=os.getpid() and receipt['weights']==actor.sha256
                  and [x['scene_id'] for x in receipt['trials']]==[r['scene_id'] for r in qualification_rows],
                  'independent qualification worker and exact roster')
        for count in receipt['counts']:
            p.require(count['role']==p.QUALIFICATION and count['kind'] in ('trial','construct','reset','rebuild','step'),
                      'qualification budget scope')
            budget.add(count['role'],count['kind'],count['count'])
        qualifications[slot] = receipt
        return receipt

    for stepslot,current in enumerate(p.SLOTS):
        support_rows = p.role_rows(rows,root,p.SUPPORT,current)
        batch,cases = support(support_rows,budget,factory,ground,actors,end_to_end=(arm=='A'))
        support_cases[current],samples[current] = cases,batch
        if arm=='A':
            if batch:
                direct = train(batch,root+701,direct)
            if stepslot==0:
                old_before = retention(retained,direct,budget,factory,ground)
            continue
        transfer = arm=='D' and current=='wood_refill' and old is not None
        qualification_rows = p.role_rows(rows,root,p.QUALIFICATION,current)
        if transfer or batch:
            actor = old if transfer else train(batch,root+701+stepslot,prior if current=='stone_far' else None)
            actors[current] = actor
            receipt = certify(current,actor)
            bank.register(current,actor,receipt,old_slot='wood_open' if transfer else None)
        if current=='wood_open':
            old = bank.entries.get('wood_open',(None,None))[1]
            old_before = retention(retained,old,budget,factory,ground)
        if arm=='D' and current=='wood_second' and samples['wood_open'] and batch:
            prior = train(samples['wood_open']+batch,root+701,pooled=True)
    if arm=='A' and direct:
        qualification_rows = p.role_rows(rows,root,p.QUALIFICATION,'chain')
        receipt = certify('chain',direct)
        p.require(receipt['assessment']==e.verdict(receipt['trials']) and
                  receipt['before']==receipt['after']==direct.parameter_sha256,'A qualification integrity')
        if receipt['assessment']['status']!='passed':
            direct = None
    after = retention(retained,direct if arm=='A' else old,budget,factory,ground)
    terminals = [e.composition(row,arm,view,bank,direct,budget,factory,ground)
                 for row in p.role_rows(rows,root,p.COMPOSITION)]
    return dict(root=root,arm=arm,producer_pid=os.getpid(),costs=budget.rows(),support=support_cases,qualifications=qualifications,
                registered={slot:dict(sha256=actor.sha256,module_id=module.module_id)
                            for slot,(module,actor) in bank.entries.items()},
                extensions=sorted(bank.extensions),direct=direct.sha256 if direct else None,
                optimizer=optimizers,retention={'before':old_before,'after':after},terminal=terminals)
