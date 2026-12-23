"""Preregistered root-paired readout, with no environment or artifact writes."""
from collections import Counter
from math import comb
import random

from experiments import crafter_knowledge_skill_bridge_v2_formal_dev4_manifests_v1 as manifests

p=manifests.p
CONFIG=p.CONFIG/f'{p.NAME}_formal_dev4_analysis_v1.json'
ANALYSIS=dict(schema='crafter-bridge-v2-formal-dev4-analysis-v1',primary_contrasts=['C-B','D-C'],
              paired_unit='root',roots=12,episodes_per_root_arm=24,episodes_per_stratum_root_arm=12,
              bootstrap=dict(replicates=20000,seed=2026121604,confidence=.95,method='paired_root_percentile_linear'),
              sign_test=dict(method='two_sided_exact_binomial',ties='discard',all_ties_p=1.),
              missing_or_technical_fault='no_formal_statistics_before_all_48_units_pass_readonly_integrity',
              scientific_failures='retain_in_denominator',multiplicity='report_both_raw_and_Holm_adjusted_sign_p')


def sign_test(deltas):
    pos=sum(x>0 for x in deltas)
    neg=sum(x<0 for x in deltas)
    n=pos+neg
    prob=min(1.,2*sum(comb(n,i) for i in range(min(pos,neg)+1))/2**n) if n else 1.
    return dict(positive=pos,negative=neg,ties=len(deltas)-n,p_value=prob)


def percentile(values,q):
    index=q*(len(values)-1)
    floor=int(index)
    return values[floor]+(values[min(len(values)-1,floor+1)]-values[floor])*(index-floor)


def summarize(units,roots,*,cost,coverage,config=ANALYSIS):
    p.require(config==ANALYSIS and len(roots)==12 and len(set(roots))==12,'frozen analysis')
    by={(u['root'],u['arm']):u for u in units}
    p.require(len(units)==48 and set(by)==set((r,a) for r in roots for a in p.ARMS)
              and set(coverage)=={f'{r}/{a}' for r,a in by},'complete and independently replayed matrix')
    per_root={}; totals={a:Counter() for a in p.ARMS}; ops={a:Counter() for a in p.ARMS}
    retained={a:Counter() for a in p.ARMS}; summaries={}
    for r in roots:
        per_root[str(r)]={}
        roster=None
        for arm in p.ARMS:
            u=by[r,arm]; trials=u['terminal']
            ids=[(t['scene_id'],t['kind']) for t in trials]
            p.require(len(ids)==24 and len(set(ids))==24 and Counter(k for _,k in ids)==dict.fromkeys(p.STRATA,12)
                      and all(t['root']==r and t['arm']==arm and type(t['success']) is bool and t['fallback_calls']==0
                              for t in trials),'frozen terminal denominator or illegal fallback')
            p.require(roster is None or roster==ids,'unpaired root scenes')
            roster=ids
            wins={k:sum(t['success'] for t in trials if t['kind']==k) for k in p.STRATA}
            per_root[str(r)][arm]=dict(strata=wins,wins=sum(wins.values()))
            totals[arm].update(wins)
            unit_cost=Counter()
            for row in u['costs']:
                unit_cost[row['kind']]+=row['count']
            ops[arm].update(unit_cost)
            table={}
            for phase in ('before','after'):
                rr=u['retention'][phase]
                p.require(len(rr)==8 and len({t['scene_id'] for t in rr})==8,'fixed retention denominator')
                table[phase]=[sum(t['success'] for t in rr),8]
                retained[arm][phase]+=table[phase][0]
            p.require(all(i['scene_id']==j['scene_id'] for i,j in zip(u['retention']['before'],u['retention']['after'],strict=True)),
                      'retention before-after pairing')
            retained[arm]['forgotten']+=sum(b['success'] and not a['success'] for b,a in zip(
                u['retention']['before'],u['retention']['after'],strict=True))
            calls=[q for t in trials for q in t['requests'] if q['slot']=='wood_refill' and q['selected_spi']=='wood_open'
                   and q['steps']>0]
            p.require(all(q['gradient_updates']==0 and q['weights']==u['registered']['wood_open']['sha256'] for q in calls),
                      'actual old Policy reuse')
            probe=u['reuse_probe']
            summaries[f'{r}/{arm}']=dict(cost=dict(unit_cost),retention=table,reuse_calls=len(calls),
                 reuse_successes=sum(q['status']=='success' for q in calls),
                 adapt_fallback=bool(probe and any(o['slot']=='wood_refill' for o in u['optimizer'])),
                 probe=probe['assessment'] if probe else None,
                 qualification={slot:q['assessment'] for slot,q in u['qualifications'].items()},
                 coverage_passed=coverage[f'{r}/{arm}']['passed'])
    delta={}
    for a,b in (('C','B'),('D','C')):
        delta[a+'-'+b]=[per_root[str(r)][a]['wins']-per_root[str(r)][b]['wins'] for r in roots]
    rng=random.Random(config['bootstrap']['seed']); boot={k:[] for k in delta}
    for _ in range(config['bootstrap']['replicates']):
        sample=[rng.randrange(12) for _ in range(12)]
        for label,values in delta.items():
            boot[label].append(sum(values[i] for i in sample)/288)
    pairs={}
    for label,values in delta.items():
        ordered=sorted(boot[label]); raw=sign_test(values)
        pairs[label]=dict(root_win_differences=values,net_successes=sum(values),mean_rate_difference=sum(values)/288,
                          bootstrap_ci95=[percentile(ordered,.025),percentile(ordered,.975)],sign_test=raw)
    ordered=sorted(pairs,key=lambda x:pairs[x]['sign_test']['p_value']); previous=0.
    for rank,key in enumerate(ordered):
        previous=max(previous,min(1.,(len(ordered)-rank)*pairs[key]['sign_test']['p_value']))
        pairs[key]['sign_test']['holm_p_value']=previous
    return dict(schema=config['schema'],roots=list(roots),analysis=config,units=48,episodes=1152,
        arm={a:dict(strata={k:dict(wins=totals[a][k],n=144,rate=totals[a][k]/144) for k in p.STRATA},
                wins=sum(totals[a].values()),n=288,success_rate=sum(totals[a].values())/288,
                physical=dict(ops[a]),retention=dict(before=retained[a]['before'],after=retained[a]['after'],
                    denominator=96,forgotten=retained[a]['forgotten'],after_rate=retained[a]['after']/96,
                    zero_forgetting=retained[a]['forgotten']==0,
                    fully_retained=retained[a]['before']==retained[a]['after']==96)) for a in p.ARMS},
        paired=pairs,per_root=per_root,per_unit=summaries,operations=cost,
        saved_updates_C_minus_D=ops['C']['update']-ops['D']['update'])
