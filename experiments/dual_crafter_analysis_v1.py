"""Cross-fitted two-decision comparison. No environment, weights or final data."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path
from statistics import mean
import json
import sys

BASE = Path('/data/zl202621/KECRL/results/dual-crafter-dev-20261221-v1')
ROOTS = tuple(str(i) for i in range(2026123101,2026123105))
SKILLS = ('wood_open','stone_far')
NEEDS = {'ww': SKILLS[0], 'ss': SKILLS[1], 'sw': SKILLS[0]}
MODES = ('coupled','direct','immediate','dependency','knowledge_only')
TEST = 'test'


def choose(gains, rates, mode, pending=True, budget=2):
    """rates[practice] predicts valid probe rate after paying for that practice.
    rates[None] is the unpracticed rate. Negative gains are allowed.
    """
    if mode not in MODES or budget not in (0,1,2):
        raise ValueError('invalid decision problem')
    if not all(0 <= rates[k] <= 1 for k in (None,*SKILLS)) or not all(-1<=gains[k]<=1 for k in SKILLS):
        raise ValueError('invalid probability or ability gain')
    reward = {s: (0 if mode=='knowledge_only' else .5*gains[s]) for s in SKILLS}
    options = ([TEST] if pending else []) + list(SKILLS)
    def value(seq):
        total = 0
        for i,a in enumerate(seq):
            if a==TEST:
                total += rates[seq[i-1] if i else None]
            else:
                total += reward[a]
        return total
    if mode=='immediate':
        seq = []
        for _ in range(budget):
            possible = [a for a in options if a not in seq]
            best = max(possible,key=lambda a:value(seq+[a]))
            if value(seq+[best]) <= value(seq):
                break
            seq.append(best)
        return seq
    # Stop at a tie with a shorter plan. Prefer immediate evidence for equal value.
    plans = [seq for n in range(budget+1) for seq in permutations(options,n)]
    return list(max(plans, key=value))


def read(directory, stage):
    meta = json.loads((directory/stage/'done.json').read_bytes())
    raw = (directory/stage/'records.json').read_bytes()
    if (sha256(raw).hexdigest()!=meta['sha'] or meta['backend']!=directory.name or
            meta['stage']!=stage or meta['pin']!=json.loads((directory/'plan/done.json').read_bytes())['pin']):
        raise ValueError('unbound data')
    return json.loads(raw)


def summarize(directory):
    audits = read(directory,'audit')
    fits, quals, results = [read(directory, s) for s in ('fit','qualify','measure')]
    panel = {}
    for root in ROOTS:
        def group(n):
            return results[root+'/'+n]['trials']
        practice = {}
        for s in SKILLS:
            key = root+'/'+s
            practice[s] = dict(passed=quals[key]['assessment']['status']=='passed',
                               successes=quals[key]['assessment']['successes'],
                               cost=sum(len(t['trace']) for rec in [fits[key],quals[key]] for t in rec['trials']))
        entry = {}
        for phase, keys in [('ability',SKILLS),('probe',NEEDS)]:
            for k in keys:
                for mode in ('cold','licensed','rule'):
                    name = '/'.join((phase,k,mode))
                    trials = group(name)
                    valid = [t['outcome'] is not None if phase=='probe' else t['acquired'] for t in trials]
                    entry[name] = dict(n=len(trials), ok=sum(valid),
                                       positives=sum(t['outcome']==1 for t in trials),
                                       steps=sum(len(t['trace']) for t in trials))
                    if phase=='probe':
                        paired = group('provided/'+k+'/direct')
                        for t,other in zip(trials,paired,strict=True):
                            if not (t['scene_id']+'/provided'==other['scene_id'] and
                                    t['seed']==other['seed'] and t['family']==other['family']
                                    and t['trace'][0]['goal']=='experimental_submit'
                                    and t['observations'][0]['inventory']==t['observations'][1]['inventory']):
                                raise ValueError('pair')
                            if t['outcome'] is not None and t['outcome']!=other['outcome']:
                                raise ValueError('inconsistent prepared vs provided')
                        entry['provided/'+k] = dict(n=len(paired), ok=sum(t['outcome']==1 for t in paired),
                                                    steps=len(paired)*2)
        panel[root] = dict(practice=practice, observed=entry)
    totals = {k:{m:sum(r['observed'][k][m] for r in panel.values()) for m in v}
              for k,v in panel[ROOTS[0]]['observed'].items()}
    return dict(backend=directory.name, accounting=audits, panel=panel, totals=totals,
                decisions=decisions(panel))


def decisions(panel):
    rows = []
    for root in ROOTS:
        other = [panel[r]['observed'] for r in ROOTS if r!=root]
        def predicted(name):
            return mean(o[name]['ok']/o[name]['n'] for o in other)
        gains = {s: predicted('ability/'+s+'/licensed')-predicted('ability/'+s+'/cold') for s in SKILLS}
        for condition,questions in [('E1',NEEDS),('E2',NEEDS),('E3',[None])]:
            for q in questions:
                for mode in MODES:
                    # No sw observations, even on calibration roots. Direct tabular
                    # fallback pools across questions. A public dependency heuristic
                    # is a separate full-information challenge.
                    rates = {}
                    for s in (None,*SKILLS):
                        if condition=='E3':
                            rate = 0.
                        elif condition=='E2':
                            rate = mean(predicted('provided/'+i) for i in ('ww','ss'))
                        elif mode=='dependency':
                            rate = float(s==NEEDS[q])
                        else:
                            known = (['ww','ss'] if q=='sw' and mode=='direct' else ['ww' if q=='sw' else q])
                            rate = mean(predicted('probe/'+i+('/licensed' if s==NEEDS[i] else '/cold'))
                                        for i in known)
                        rates[s] = rate
                    actions = choose(gains,rates,mode,pending=q is not None)
                    # Only here may the held-out root's realized outcomes enter.
                    obs = panel[root]['observed']
                    tried, valid, steps, predicted_rate = [], 0, 0, None
                    for a in actions:
                        if a!=TEST:
                            tried.append(a)
                            steps += panel[root]['practice'][a]['cost']
                        else:
                            predicted_rate = rates[tried[0] if tried else None]
                            key = ('provided/'+q if condition=='E2' else 'probe/'+q+
                                   ('/licensed' if NEEDS[q] in tried else '/cold'))
                            valid = obs[key]['ok']
                            steps += obs[key]['steps']
                    if steps>3200:
                        raise ValueError('per decision stream cap')
                    score = sum(obs['ability/'+s+('/licensed' if s in tried else '/cold')]['ok'] for s in SKILLS)
                    rows.append(dict(root=root,condition=condition,q=q,mode=mode,actions=actions,
                                     valid=valid,ability=score,steps=steps,expected_rate=predicted_rate))
    return rows


def brief(report):
    print(report['accounting'])
    for k,v in report['totals'].items():
        print(k,v)
    for condition in ('E1','E2','E3'):
        for mode in MODES:
            rows = [d for d in report['decisions'] if d['condition']==condition and d['mode']==mode]
            print(condition,mode,len(rows),*[sum(r[k] for r in rows) for k in ('valid','ability','steps')],
                  sorted({tuple(r['actions']) for r in rows}))


if __name__=='__main__':
    backend = sys.argv[1]
    if backend not in ('synthetic','native'):
        raise ValueError('development only')
    report = summarize(BASE/backend)
    with (BASE/backend/'analysis.json').open('x') as f:
        json.dump(report,f,sort_keys=True,allow_nan=False)
    brief(report)
