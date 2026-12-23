"""Post-development readback. No torch, native imports, fitting or environment calls."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from experiments import dual_crafter_analysis_v1 as analysis

ROOT = analysis.BASE / 'native'


def verify(value, reason):
    if not value:
        raise ValueError(reason)


def check_world(trial, material, target):
    states = trial['observations']
    steps = trial['trace']
    before = states[0]['inventory']
    verify(before[material]==0 and before[target]==0 and steps[0]['goal']=='experimental_submit'
           and states[1]['inventory']==before, 'negative control')
    if trial['outcome'] is None:
        verify(not trial['acquired'] and all(s['goal']!='experimental_submit' for s in steps[1:]),
               'invalid trial admitted')
        return False
    verify(steps[-1]['goal']=='experimental_submit' and states[-1]['inventory'][target]==1 and
           steps[-1]['achievement'][target]==1, 'positive result')
    verify(states[-2]['inventory']==dict(before,**{material:1}), 'public precondition')
    deltas = [i for i in range(1,len(steps)-1)
              if states[i]['inventory'][material]<states[i+1]['inventory'][material]]
    verify(len(deltas)==1 and steps[deltas[0]]['action']==4 and steps[deltas[0]]['achievement'][material]==1,
           'unearned material')
    for state in (states[0],states[-2]):
        verify(any(max(abs(x),abs(y))<=1 and tile=='table' for x,y,tile in state['tiles']), 'table')
    return True


def review():
    recorded = json.loads((ROOT/'analysis.json').read_bytes())
    verify(recorded==analysis.summarize(ROOT), 'analysis drift')
    before = (ROOT.parent/'analysis-before-native.sha').read_text().split()[0]
    verify(before==sha256(Path(analysis.__file__).read_bytes()).hexdigest(),'analysis code')
    groups = analysis.read(ROOT,'plan')['groups']
    quals = analysis.read(ROOT,'qualify')
    measured = analysis.read(ROOT,'measure')
    binding = (ROOT/'plan/binding.json').read_bytes()
    verify(sha256(binding).hexdigest()==json.loads((ROOT/'plan/done.json').read_bytes())['pin'],'source binding')
    for path, digest in json.loads(binding).items():
        verify(sha256(Path(path).read_bytes()).hexdigest()==digest, path)
    for phase in ('fit','qualify','measure'):
        file = ROOT/phase/'events.jsonl'
        verify(sha256(file.read_bytes()).hexdigest()==json.loads((file.parent/'done.json').read_bytes())['events'],
               'journal SHA')
        events = [json.loads(line) for line in file.read_bytes().splitlines()]
        counts = Counter(row['kind'] for row in events[::2])
        stage = recorded['accounting'][phase]
        verify(counts['step']==stage['steps'] and counts['update']==stage['updates']
               and all(counts[k]==stage['episodes'] for k in ('reset','construct','rebuild','trial')), 'charged')
    entries = []
    failures = Counter()
    for root in analysis.ROOTS:
        rows = groups[root]
        subset = {k:v for k,v in measured.items() if k.startswith(root+'/')}
        record = dict(root=root)
        costs = recorded['panel'][root]['practice']
        for s in analysis.SKILLS:
            q = quals[root+'/'+s]
            verify(len(q['trials'])==48 and all(t['status']=='success' and t['handoff_observed']
                   for t in q['trials']) and {t['preset_heading'] for t in q['trials']}==set(range(4))
                   and q['before']==q['after'] and q['assessment']['status']=='passed', 'qualification')
            record[s+'_qualification']=q['assessment']['successes']
        record['practice_steps'] = sum(v['cost'] for v in costs.values())
        record['measure_steps'] = sum(len(t['trace']) for v in subset.values() for t in v['trials'])
        record['physical_steps'] = record['practice_steps']+record['measure_steps']
        verify(record['physical_steps']<=5151,'root cap')
        for mode in ('rule','licensed','cold'):
            record['ability_'+mode] = sum(t['acquired'] for k,v in subset.items()
                if '/ability/' in k and k.endswith('/'+mode) for t in v['trials'])
            for q in ('ww','ss','sw'):
                item = 'stone' if q=='ss' else 'wood'
                target = 'wood_pickaxe' if q=='ww' else 'stone_pickaxe'
                trials = subset[f'{root}/probe/{q}/{mode}']['trials']
                direct = subset[f'{root}/provided/{q}/direct']['trials']
                for t,h in zip(trials,direct,strict=True):
                    verify(h['observations'][0]['inventory']==dict(t['observations'][0]['inventory'],**{item:1})
                           and len(h['trace'])==1 and h['observations'][1]['inventory'][target]==1, 'direct twin')
                    if t['outcome'] is None:
                        failures[mode+'/'+t['status']]+=1
                verify(len(trials)==13, 'question coverage')
                record[q+'_'+mode] = sum(check_world(t,item,target) for t in trials)
        def structure(row):
            return tuple(tuple(t) for t in row['tiles'] if t[2] in ('tree','stone','table'))
        train = {structure(r) for r in rows['fit/wood_open']}
        probes = [structure(r) for q in ('ww','ss','sw') for r in rows['probe/'+q]]
        record['probe_structure_seen'] = sum(s in train for s in probes)
        entries.append(record)
    verify(sum(i['physical_steps'] for i in entries)==sum(k['steps'] for k in recorded['accounting'].values()),
           'physical sum')
    sensitivity = {}
    for order in (analysis.SKILLS, analysis.SKILLS[::-1]):
        with patch.object(analysis,'SKILLS',order):
            dec = analysis.decisions(recorded['panel'])
        sensitivity[order[0]] = {m:sum(d['valid'] for d in dec if d['condition']=='E1' and d['mode']==m)
                                 for m in analysis.MODES}
    return dict(roots=entries, failures=dict(failures), tie_order=sensitivity)


if __name__=='__main__':
    report = review()
    print(json.dumps(report,indent=2))
    with (ROOT/'posthoc.json').open('x') as f:
        json.dump(report,f,indent=2)
    with (ROOT/'roots.csv').open('x') as f:
        writer = csv.DictWriter(f,fieldnames=list(report['roots'][0]))
        writer.writeheader()
        writer.writerows(report['roots'])
