"""Dev4 independent qualification and frozen-action replay."""
from collections import Counter
import os

from experiments import crafter_knowledge_skill_bridge_v2_dev4_budget as meter
from experiments import crafter_knowledge_skill_bridge_v2_dev2_entry as dev2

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
    probe = unit['reuse_probe']
    refill = qualifications.get('wood_refill')
    old_receipt = qualifications.get('wood_open')
    expected_probe = arm == 'D' and old_receipt is not None and old_receipt['assessment']['status'] == 'passed'
    p.require((probe is not None) == expected_probe, 'reuse attempt iff registered wood_open')
    if probe is not None:
        p.require(probe['weights'] == old_receipt['weights'], 'reuse probe is the old frozen Policy')
        p.require((probe == refill) == (probe['assessment']['status'] == 'passed'),
                  'successful extension must select probe, failed probe cannot be registered')
    stage_receipts = [(slot,qualifications[slot],True) for slot in (*p.SLOTS,'chain') if slot in qualifications]
    if probe is not None and probe != refill:
        stage_receipts.insert(0,('wood_refill',probe,False))
    for slot,receipt,effective in stage_receipts:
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
        if arm!='A' and effective:
            old_slot='wood_open' if slot=='wood_refill' and probe is not None and probe==receipt else None
            bank.register(slot,selected,receipt,old_slot=old_slot)
    p.require(bank.extensions==extensions and unit['registered']=={
        k:dict(sha256=a.sha256,module_id=m.module_id) for k,(m,a) in bank.entries.items()},'registered Module ledger')
    direct=actor(unit['direct']) if unit['direct'] else None
    p.require((direct is None) or (arm=='A' and qualifications['chain']['assessment']['status']=='passed'
                                  and direct.sha256==qualifications['chain']['weights']),'A policy gate')

    optimizers=unit['optimizer']
    for item in optimizers:
        k=item['update_kind']
        p.require(k=='update' and item['updates']==48 and (arm=='A' or item['prior'] is None),
                  'fixed optimizer allocation')
        actor(item['weights'])
        meter.add(p.SUPPORT,k,item['updates'])
    if arm!='A':
        cold = {item['slot']:item for item in optimizers}
        effective_cold = set(qualifications) - ({'wood_refill'} if probe is not None and probe == refill else set())
        p.require(len(cold)==len(optimizers) and set(cold)==effective_cold
                  and all(item['seed']==root+701+p.SLOTS.index(slot)
                          and item['weights']==qualifications[slot]['weights']
                          for slot,item in cold.items()), 'one fixed cold fit per selected adapted slot')
        if probe is not None and refill is None:
            p.require(not any(case['labels'] for case in support_cases['wood_refill']),
                      'fallback must adapt if support labels exist')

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
    no_violations = no_violations and (probe is None or probe['assessment']['hard_violations']==0)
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



def passed_qualification(row):
    return bool(row and row['status']=='passed' and row['valid']==48
                and row['wilson_lower']>=.80 and row['hard_violations']==0
                and row['headings']==[0,1,2,3])


def summarize(units, integrity):
    from collections import defaultdict

    totals = Counter()
    report, qualifications = {}, {}
    for u in units:
        key = f"{u['root']}/{u['arm']}"
        arm = u['arm']
        strata = {kind:sum(t['success'] for t in u['terminal'] if t['kind']==kind) for kind in p.STRATA}
        p.require(len(u['terminal'])==24 and all(
            sum(t['kind']==k for t in u['terminal'])==12 for k in p.STRATA), 'fixed 24 terminal denominator')
        totals.update({(arm,k):v for k,v in strata.items()})
        calls = [r for t in u['terminal'] for r in t['requests']
                 if r['slot']=='wood_refill' and r['selected_spi']=='wood_open' and r['steps']]
        retention = {phase:[sum(t['success'] for t in rows),len(rows)] for phase,rows in u['retention'].items()}
        q = u['reuse_probe']
        seen_refill = u['qualifications'].get('wood_refill')
        results = {slot:u['qualifications'].get(slot,{}).get('assessment')
                   for slot in (('chain',) if arm=='A' else p.SLOTS)}
        qualifications[key] = results
        report[key] = dict(strata=strata,wins=sum(strata.values()),physical_steps=sum(
            x['count'] for x in u['costs'] if x['kind']=='step'),
            optimizer_updates=sum(x['updates'] for x in u['optimizer']),
            freezes_without_update=len(calls),frozen_call_successes=sum(r['status']=='success' for r in calls),
            fallback=int(q is not None and seen_refill is not None and q!=seen_refill),
            reuse_probe=q['assessment'] if q else None,
            reuse_probe_cost=q['counts'] if q else [],
            retention=retention, reasons=dict(Counter(str(t['reason']) for t in u['terminal'] if not t['success'])))
        p.require(all(r['gradient_updates']==0 and r['weights']==u['registered']['wood_open']['sha256']
                      for r in calls), 'frozen reuse provenance')
    by_arm = {a:{k:totals[a,k] for k in p.STRATA} for a in p.ARMS}
    pair = {a+'-'+b:[report[f'{r}/{a}']['wins']-report[f'{r}/{b}']['wins'] for r in p.DEV_ROOTS]
            for a,b in [('C','B'),('D','C')]}
    updates = {a:sum(report[f'{r}/{a}']['optimizer_updates'] for r in p.DEV_ROOTS) for a in p.ARMS}
    reused_roots = [r for r in p.DEV_ROOTS if report[f'{r}/D']['freezes_without_update']>0
                    and report[f'{r}/C']['optimizer_updates']-report[f'{r}/D']['optimizer_updates']==48]
    checks = dict(independent_integrity=integrity,
                  six_slots=all(passed_qualification(q) for key,slots in qualifications.items()
                                if not key.endswith('/A') for q in slots.values()),
                  layer_floor=all(by_arm[arm][k]>=39 for arm in 'CD' for k in p.STRATA),
                  knowledge_gain=sum(pair['C-B'])>=24,
                  reuse_noninferiority_margin_met=sum(pair['D-C'])>=-2,
                  reused_and_saved_at_least_3_roots=len(reused_roots)>=3,
                  fewer_updates=updates['D']<updates['C'],
                  retention_100=all(v==[8,8] for key,u in report.items() if key[-1] in 'BCD'
                                    for v in u['retention'].values()))
    return dict(passed=all(checks.values()),checks=checks,counts=by_arm,paired=pair,
                totals={a:sum(v.values()) for a,v in by_arm.items()},all_updates=updates,
                reuse_and_saved_roots=reused_roots,slots=qualifications,per_unit=report)


def assess(units, manifest, views, load_weight, ground, expected_first):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','independent audit hides CUDA')
    rows=validate_manifest(manifest)
    by={(u['root'],u['arm']):u for u in units}
    p.require(len(units)==16 and set(by)=={(r,a) for r in p.DEV_ROOTS for a in p.ARMS},
              'full development matrix required')
    for r in p.DEV_ROOTS:
        a,b,c,d=[by[r,arm] for arm in p.ARMS]
        p.require(views[r]['C']==views[r]['D'] and b['optimizer']==c['optimizer']
                  and b['registered']==c['registered'], 'knowledge-only B/C; same verified knowledge C/D')
        for slot in p.SLOTS[:4]:
            p.require([o for o in c['optimizer'] if o['slot']==slot]
                      == [o for o in d['optimizer'] if o['slot']==slot]
                      and c['registered'].get(slot)==d['registered'].get(slot),
                      'C/D pre-intervention training and registration must agree')
        scenes=[t['scene_id'] for t in a['terminal']]
        p.require(all([t['scene_id'] for t in u['terminal']]==scenes for u in (b,c,d)),
                  'exactly paired terminal worlds')
    first,pairs={},{}
    coverage={}
    for u in units:
        with dev2.override(e,{'Budget':meter.metering(u['arm'])}):
            coverage[f"{u['root']}/{u['arm']}"]=audit_unit(u,rows,views[u['root']][u['arm']],
                  lambda sha:load_weight(u['root'],u['arm'],sha),ground,first,pairs)
    p.require(all(expected_first.get(k)==v for k,v in pairs.items()), 'exact admitted public first frames')
    gate=summarize(units, all(x['passed'] for x in coverage.values()))
    return dict(gate=gate,coverage=coverage,unique_initial_rgb=len(first),units=16,episodes=384,
                native_constructs=0,native_steps=0,updates=0,formal_payload_hashes=0)
