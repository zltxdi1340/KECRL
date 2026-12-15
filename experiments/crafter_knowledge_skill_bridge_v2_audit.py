"""Read-only development replay, physical accounting and root-level admission."""
from collections import Counter, defaultdict
from io import BytesIO
import base64
import os
import zlib

import numpy as np

from experiments import crafter_knowledge_skill_bridge_v2_protocol as p
from experiments import crafter_knowledge_skill_bridge_v2_execution as e
from experiments import crafter_knowledge_skill_bridge_v2_development as dev


def decode(state):
    stream = zlib.decompressobj()
    raw = stream.decompress(base64.b64decode(state['rgb'],validate=True),64*64*3+1)
    p.require(len(raw)==64*64*3 and stream.eof and not stream.unused_data
              and p.digest(raw)==state['rgb_sha256'],'archived RGB digest')
    return e.public.Public(np.frombuffer(raw,dtype=np.uint8).reshape(64,64,3),state['inventory'])


class Readback:
    """Consumes recorded transitions. No native environment object is constructed."""
    def __init__(self, captures):
        self.captures = {x['scene_id']:x for x in captures}
        p.require(len(self.captures)==len(captures),'duplicate replay identity')

    def __call__(self,row,role,budget,_):
        for kind in ('construct','reset','rebuild'):
            budget.add(role,kind)
        return RecordedEpisode(self.captures[row['scene_id']])


class RecordedEpisode:
    def __init__(self,receipt):
        self.states = iter(receipt['observations'])
        self.transitions = iter(receipt['trace'])
        self.public = decode(next(self.states))

    def step(self,action):
        row = next(self.transitions,None)
        p.require(row is not None and row['action']==action,'frozen action disagreement')
        self.public = decode(next(self.states))
        return self.public,row['achievement'],row['done']


def counts(rows):
    counter = Counter()
    for row in rows:
        key = (row['role'],row['kind'])
        p.require(key not in counter and type(row['count']) is int and row['count']>0,'ledger counter')
        counter[key] = row['count']
    return counter


def audit_frames(capture,row,ground,first,pairs):
    p.require((capture['scene_id'],capture['role'],capture['seed'],capture['family'],capture['preset_heading'])
              == (row['scene_id'],row['role'],row['seed'],row['family'],row['facing']),'capture role lineage')
    trace,states = capture['trace'],capture['observations']
    p.require(len(states)==len(trace)+1 and states[0]['heading']==-1,'public frame count')
    for index,state in enumerate(states):
        view=decode(state)
        p.require(e.packet(view,ground,state['heading'])==state,'grounding must replay from RGB')
        if index:
            transition=trace[index-1]
            old=states[index-1]
            heading=transition['action'] if transition['action']<4 else old['heading']
            p.require(state['heading']==heading and e.hard_guard(old,transition['goal'],transition['action']) is None,
                      'inherited heading and physical hard guard')
    key = states[0]['rgb_sha256']
    p.require(first.setdefault(key,row['scene_id'])==row['scene_id']
              and pairs.setdefault(row['scene_id'],key)==key, 'role/scene RGB collision or paired drift')


def evaluate_gate(terminals, *, independently_audited, coverage_complete):
    gate = p.framework()['development_gate']
    p.require(len(terminals)==384, '384 complete terminal trials required')
    groups = defaultdict(list)
    seen = set()
    for row in terminals:
        key = (row['root'],row['arm'],row['scene_id'])
        p.require(key not in seen and row['root'] in p.DEV_ROOTS and row['arm'] in p.ARMS
                  and row['kind'] in p.STRATA and type(row['success']) is bool
                  and row['fallback_calls']==0,'development trial identity or fallback')
        seen.add(key)
        groups[row['root'],row['arm'],row['kind']].append(row)
    p.require(all(len(groups[root,arm,kind])==12 for root in p.DEV_ROOTS for arm in p.ARMS for kind in p.STRATA),
              'four paired roots, twelve trials per stratum')
    outcomes = Counter()
    per_root = Counter()
    divergence,reuse = Counter(),Counter()
    for (root, arm, kind),rows in groups.items():
        if arm!='A':
            for row in rows:
                p.require(all(req['gradient_updates']==0 for req in row['requests']),'invocation updates')
        outcomes[arm,kind] += sum(row['success'] for row in rows)
        per_root[root,arm] += sum(row['success'] for row in rows)
        if arm=='D':
            reuse[root] += sum(req['steps']>0 and req['selected_spi'] is not None
                               and req['selected_spi']!=req['slot']
                               for row in rows for req in row['requests'])
    for root in p.DEV_ROOTS:
        for kind in p.STRATA:
            by_arm = {a:{x['scene_id']:x for x in groups[root,a,kind]} for a in p.ARMS}
            p.require(all(set(by_arm[a])==set(by_arm['A']) for a in p.ARMS),'unpaired development scene')
            if kind==p.STRATA[0]:
                for scene,c in by_arm['C'].items():
                    b=by_arm['B'][scene]
                    pairs=b['requests'][:1]+c['requests'][:1]
                    divergence[root] += (len(pairs)==2 and [x['slot'] for x in pairs]==['wood_second','forge_wood']
                                         and all(x['steps']>0 and x['selected_spi'] for x in pairs))
    comparison={}
    for label,left,right in [('C_minus_B','C','B'),('D_minus_C','D','C')]:
        differences=[per_root[r,left]-per_root[r,right] for r in p.DEV_ROOTS]
        total=sum(differences)
        nonnegative=sum(d>=0 for d in differences)
        positive=sum(d>0 for d in differences)
        comparison[label]=dict(differences=differences,net_successes=total,
            nonnegative_roots=nonnegative,positive_roots=positive,
            passed=total>=gate['primary_pairs'][label] and nonnegative>=gate['min_nonnegative_roots_per_pair']
                   and positive>=gate['min_positive_roots_per_pair'])
    floors={arm:{kind:outcomes[arm,kind] for kind in p.STRATA} for arm in p.ARMS}
    pass_floors = all(floors[arm][kind]>=minimum for arm,minimum in gate['minimum_success_count_per_stratum'].items()
                      for kind in p.STRATA)
    passed = (independently_audited is True and coverage_complete is True and pass_floors
              and all(x['passed'] for x in comparison.values())
              and all(divergence[r]>=gate['min_B_C_witness_request_divergence_per_root']
                      and reuse[r]>=gate['min_D_executed_frozen_cross_SPI_requests_per_root'] for r in p.DEV_ROOTS))
    return dict(passed=passed,counts=floors,paired=comparison,divergence=dict(divergence),reuse=dict(reuse),
                independently_audited=independently_audited,coverage_complete=coverage_complete)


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
    p.require(set(support_cases)==set(p.SLOTS),'support slots')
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
        p.require(len(case['trace'])<=12,'support/retention step cap')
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
            if case['handoff_observed'] and arm!='A':
                state=case['observations'][offset]
                p.require(e.start_supported(row['slot'],state) and (row['upstream'] is None or
                          (prefix is not None and prefix['status']=='success' and state['heading'] in range(4))),
                          'observed support handoff')
                if row['upstream'] and row['slot'] in ('forge_wood','forge_stone'):
                    p.require(not e.public.near_table(e.tiles(state)),'support actual table return')

    if arm=='A':
        initial=next((actor(x['weights']) for x in optimizers if x['slot']=='wood_open'),None)
        retention_actors={'before':initial,'after':direct}
    else:
        old=bank.entries.get('wood_open',(None,None))[1]
        retention_actors=dict.fromkeys(('before','after'),old)
    for phase in ('before','after'):
        captures=retention[phase]
        copied=dev.retention(p.role_rows(rows,root,p.RETENTION),retention_actors[phase],e.Budget(),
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
    coverage=dev.handoff_coverage(support_cases,qualifications)
    no_violations=all(x['assessment']['hard_violations']==0 for x in qualifications.values())
    covered = arm=='A' or all(coverage[role,slot,heading]>0 for role in (p.SUPPORT,p.QUALIFICATION)
                              for slot in p.SLOTS for heading in range(4))
    if arm=='D' and covered:
        p.require(len(prior)==1 and any(x['slot']=='stone_far' and x['prior']==prior[0]['weights']
                                      for x in optimizers), 'covered D requires actual K=0 transfer')
    inherited = Counter()
    for role,groups in ((p.SUPPORT,support_cases),
                        (p.QUALIFICATION,{k:v['trials'] for k,v in qualifications.items()})):
        for slot,cases in groups.items():
            for case in cases:
                if case['handoff_observed']:
                    end=case['observations'][case['handoff_offset']]
                    inherited[role,slot,case['preset_heading'],end['heading']]+=1
    return dict(passed=covered and no_violations,
                preset=[[*key,n] for key,n in sorted(coverage.items())],
                handoff_directions=[[*key,n] for key,n in sorted(inherited.items())])


def audit_development(units,manifest,views,load_weight,ground):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','independent audit hides CUDA')
    rows = p.validate_manifest(manifest)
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
