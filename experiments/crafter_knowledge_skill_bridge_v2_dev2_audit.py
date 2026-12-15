"""Independent development-v2 readback with shared direction-history validation."""
from collections import Counter
import os

from experiments import crafter_knowledge_skill_bridge_v2_audit as base
from experiments.crafter_knowledge_skill_bridge_v2_development import handoff_coverage, retention as replay_retention
from experiments import crafter_knowledge_skill_bridge_v2_dev2_development as dev
from experiments import crafter_knowledge_skill_bridge_v2_dev2_manifest as layouts
from experiments import crafter_knowledge_skill_bridge_v2_dev2_execution as x

p,e=layouts.p,base.e
audit_frames,counts,Readback,evaluate_gate=(base.audit_frames,base.counts,base.Readback,base.evaluate_gate)


def validate_manifest(manifest):
    p.require(manifest==layouts.build_development(),'versioned development-v2 manifest')
    layouts.check_geometry(manifest['rows'])
    return manifest['rows']


def audit_unit(unit,rows,view,load_weight,ground,first,pairs):
    root,arm=unit['root'],unit['arm']
    p.require(root in p.DEV_ROOTS and arm in p.ARMS,'audit unit identity')
    layout={row['scene_id']:row for row in p.role_rows(rows,root,p.SUPPORT)
            +p.role_rows(rows,root,p.QUALIFICATION)+p.role_rows(rows,root,p.COMPOSITION)
            +p.role_rows(rows,root,p.RETENTION)}
    actors={}
    def actor(sha):
        if sha not in actors:
            actors[sha]=e.FrozenPolicy(load_weight(sha),'cpu')
            p.require(actors[sha].sha256==sha,'frozen checkpoint SHA')
        return actors[sha]

    meter = e.Budget()
    bank=e.SkillBank()
    support_cases=unit['support']
    p.require(set(support_cases)==({'chain'} if arm=='A' else set(p.SLOTS)),'support slots')
    for slot,cases in support_cases.items():
        p.require([x['scene_id'] for x in cases]==[r['scene_id'] for r in p.role_rows(rows,root,p.SUPPORT,slot)],
                  'support roster')
    entries = [x for cases in support_cases.values() for x in cases]
    retention = unit['retention']
    for phase in ('before','after'):
        p.require([x['scene_id'] for x in retention[phase]]==[r['scene_id'] for r in p.role_rows(rows,root,p.RETENTION)],
                  'retention roster')
        entries+=retention[phase]
    for case in entries:
        row=layout[case['scene_id']]
        audit_frames(case,row,ground,first,pairs)
        limit=24 if arm=='A' and row['role']==p.SUPPORT else 12
        p.require(len(case['trace'])<=limit,'support/retention step cap')
        for key in ('trial','construct','reset','rebuild'):
            meter.add(row['role'],key)
        meter.add(row['role'],'step',len(case['trace']))
        for j,transition in enumerate(case['trace']):
            sha=transition['weights']
            if sha is not None:
                p.require(actor(sha).act(e.features(case['observations'][j],transition['goal']))==transition['action'],
                          'prefix or retention neural replay')
            else:
                p.require(row['role']==p.SUPPORT,'reference outside support')

    qualifications=unit['qualifications']
    p.require(set(qualifications)<=(set(p.SLOTS) if arm!='A' else {'chain'}),'qualification slots')
    extensions={tuple(x) for x in unit['extensions']}
    for slot in (*p.SLOTS,'chain'):
        if slot not in qualifications:
            continue
        receipt=qualifications[slot]
        selected=e.FrozenPolicy(load_weight(receipt['weights']),'cpu')
        p.require(selected.sha256==receipt['weights'] and type(receipt['producer_pid']) is int
                  and receipt['producer_pid']>0 and receipt['producer_pid'] not in (os.getpid(),unit['producer_pid']),
                  'qualification provenance')
        scheduled=p.role_rows(rows,root,p.QUALIFICATION,slot)
        trials=receipt['trials']
        p.require([x['scene_id'] for x in trials]==[r['scene_id'] for r in scheduled],'qualification roster')
        for case,row in zip(trials,scheduled,strict=True):
            audit_frames(case,row,ground,first,pairs)
        predecessor=next((row['upstream'] for row in scheduled if row['upstream']),None)
        available={predecessor:actor(qualifications[predecessor]['weights'])} if predecessor in qualifications else {}
        replay=dev.qualification(scheduled,slot,selected,available,Readback(trials),ground)
        p.require({k:v for k,v in replay.items() if k!='producer_pid'}==
                  {k:v for k,v in receipt.items() if k!='producer_pid'},'independent qualification replay')
        for (role,kind),count in counts(receipt['counts']).items():
            meter.add(role,kind,count)
        if arm!='A':
            old_slot='wood_open' if ('wood_open',slot) in extensions else None
            # A failed extension records the same old SHA and cannot register a new Module.
            if arm=='D' and slot=='wood_refill' and 'wood_open' in bank.entries:
                old_slot='wood_open'
            bank.register(slot,selected,receipt,old_slot=old_slot)
    p.require(bank.extensions==extensions and unit['registered']=={
        k:dict(sha256=a.sha256,module_id=m.module_id) for k,(m,a) in bank.entries.items()},'registered Module ledger')
    direct=actor(unit['direct']) if unit['direct'] else None
    p.require((direct is None) or (arm=='A' and qualifications['chain']['assessment']['status']=='passed'
                                  and direct.sha256==qualifications['chain']['weights']),'A policy gate')

    optimizers=unit['optimizer']
    for item in optimizers:
        k=item['update_kind']
        p.require((k=='update' and item['updates']==48) or (arm=='D' and k=='prior_update' and item['updates']==64),
                  'fixed optimizer allocation')
        actor(item['weights'])
        meter.add(p.SUPPORT,k,item['updates'])
    prior=[x for x in optimizers if x['update_kind']=='prior_update']
    p.require(len(prior)<=1,'single shared prior')
    if arm in ('B','C'):
        p.require(not any(x['prior'] for x in optimizers),'independent SPI may not inherit weights')
    if arm=='D':
        p.require(all(x['prior'] is None or (x['slot']=='stone_far' and len(prior)==1
                                            and x['prior']==prior[0]['weights']) for x in optimizers),
                  'D prior lineage')

    for cases in support_cases.values():
        for case in cases:
            row=layout[case['scene_id']]
            offset=case['handoff_offset']
            prefix=case['prefix']
            p.require(type(offset) is int and 0 <= offset <= len(case['trace']),'support handoff offset')
            if prefix is not None:
                p.require(row['upstream']==prefix['slot'] and prefix['offset']==0 and prefix['steps']==offset
                          and prefix['weights']==qualifications[prefix['slot']]['weights'],'support upstream weights')
            position=case['observations'][:offset+1]
            legal,history=x.handoff(row,position,case['trace'][:offset],prefix)
            p.require((case['handoff_observed'],case['direction_history'])==(legal,history),
                      'shared support direction-history rule')
            if arm=='A':
                stone=[]
                for j,step in enumerate(case['trace'],1):
                    before,after=case['observations'][j-1:j+1]
                    if after['inventory']['stone']>before['inventory']['stone']:
                        _,target,reason=x.teacher_action(after)
                        stone.append(dict(offset=j,target=target,visible=e.visible(after,target),reason=reason,
                            trees=[list(point) for point,mat in sorted(e.tiles(after).items()) if mat=='tree']))
                p.require(stone==case['stone_handoffs'],'A post-stone public handoff replay')

    if arm=='A':
        initial=next((actor(x['weights']) for x in optimizers if x['slot']=='chain' and x['block']==0),None)
        retention_actors={'before':initial,'after':direct}
    else:
        old=bank.entries.get('wood_open',(None,None))[1]
        retention_actors=dict.fromkeys(('before','after'),old)
    for phase in ('before','after'):
        captures=retention[phase]
        copied=replay_retention(p.role_rows(rows,root,p.RETENTION),retention_actors[phase],e.Budget(),
                             Readback(captures),ground)
        p.require(copied==captures,'retention calls changed the fixed Policy')

    trials=unit['terminal']
    scheduled=p.role_rows(rows,root,p.COMPOSITION)
    p.require([x['scene_id'] for x in trials]==[r['scene_id'] for r in scheduled],'terminal roster')
    replayer=Readback(trials)
    for row,trial in zip(scheduled,trials,strict=True):
        audit_frames(trial,row,ground,first,pairs)
        reread=e.composition(row,arm,view,bank,direct,meter,replayer,ground)
        p.require(reread==trial,'terminal request, action, score or budget mismatch')
    p.require(counts(meter.rows())==counts(unit['costs']),'physical phase totals')
    coverage=handoff_coverage(support_cases,qualifications)
    no_violations=all(x['assessment']['hard_violations']==0 for x in qualifications.values())
    covered = arm=='A' or all(coverage[role,slot,heading]>0 for role in (p.SUPPORT,p.QUALIFICATION)
                              for slot in p.SLOTS for heading in range(4))
    if arm=='D' and covered:
        p.require(len(prior)==1 and any(x['slot']=='stone_far' and x['prior']==prior[0]['weights']
                                      for x in optimizers), 'covered D requires actual K=0 transfer')
    inherited,history_counts = Counter(),Counter()
    for role,groups in ((p.SUPPORT,support_cases),
                        (p.QUALIFICATION,{k:v['trials'] for k,v in qualifications.items()})):
        for slot,cases in groups.items():
            for case in cases:
                if case['handoff_observed']:
                    end=case['observations'][case['handoff_offset']]
                    inherited[role,slot,case['preset_heading'],end['heading']]+=1
                    history_counts[role,slot,case['direction_history']]+=1
    return dict(passed=covered and no_violations,
                preset=[[*key,n] for key,n in sorted(coverage.items())],
                handoff_directions=[[*key,n] for key,n in sorted(inherited.items())],
                direction_history=[[*key,n] for key,n in sorted(history_counts.items())])


def audit_development(units,manifest,views,load_weight,ground):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','independent audit hides CUDA')
    rows = validate_manifest(manifest)
    ids = [(u['root'],u['arm']) for u in units]
    p.require(len(ids)==16 and set(ids)=={(r,a) for r in p.DEV_ROOTS for a in p.ARMS},
              'full development matrix needed before scoring')
    by_unit={(u['root'],u['arm']):u for u in units}
    for root in p.DEV_ROOTS:
        b,c=(by_unit[root,arm] for arm in ('B','C'))
        p.require(b['optimizer']==c['optimizer'] and b['registered']==c['registered'],
                  'B and C must differ only in the knowledge view')
    first,pairs={},{}
    coverage={}
    for unit in units:
        key=f"{unit['root']}/{unit['arm']}"
        coverage[key]=audit_unit(unit,rows,views[unit['root']][unit['arm']],
                                lambda sha:load_weight(unit['root'],unit['arm'],sha),ground,first,pairs)
    trials=[row for unit in units for row in unit['terminal']]
    return dict(gate=evaluate_gate(trials,independently_audited=True,
                                   coverage_complete=all(r['passed'] for r in coverage.values())),
                coverage=coverage,unique_initial_rgb=len(first),units=16,episodes=384,
                native_constructs=0,native_steps=0,updates=0)
