"""Development only. Run each stage in a new CPU process from /data."""
from collections import Counter
from dataclasses import asdict
from importlib import metadata, util
import json
import os
from pathlib import Path
import platform
import sys
from time import monotonic

import experiments
import src.environments

BASE = Path('/data/zl202621/KECRL')
SOURCE = Path('/home/zl202621/kecrl_ssd/KECRL')
# Two explicitly versioned source roots, in precedence order. No payload search.
if not (BASE / 'experiments/crafter_knowledge_skill_bridge_v2_dev4_kernel.py').exists():
    experiments.__path__.append(str(SOURCE / 'experiments'))
    src.environments.__path__.append(str(SOURCE / 'src/environments'))

import torch
from experiments import crafter_knowledge_skill_bridge_v2_dev4_kernel as kernel
from experiments import crafter_knowledge_skill_bridge_v2_dev2_initial_rgb as rgb
from experiments import crafter_knowledge_skill_bridge_v2_dev2_development as dev
from experiments import crafter_knowledge_skill_bridge_v2_audit as replay
from experiments.alfworld_kecrl_v36_custody import landlock

p, e, x = dev.p, dev.e, dev.x
check, override = p.require, kernel.base.dev2.override
public = e.public
bfs = kernel.detour.handoff.BASE_TEACHER
ROOTS = tuple(range(2026123101, 2026123105))
SLOTS = ('wood_open', 'stone_far')
# (preparation, test action, initial public inventory)
QUESTIONS = {'ww': ('wood_open', 'wood_pickaxe', [0, 0, 0, 0]),
             'ss': ('stone_far', 'stone_pickaxe', [1, 0, 1, 0]),
             'sw': ('wood_open', 'stone_pickaxe', [0, 1, 0, 0])}
STAGES = ('plan', 'fit', 'qualify', 'measure', 'audit')
CRAFT = Path(util.find_spec('crafter').origin).parent
ASSETS = CRAFT / 'assets'
OUT = BASE / 'results/dual-crafter-dev-20261221-v1'
NOTE = BASE / 'docs/dual-crafter-protocol-2026-12-21.md'


def save(path, record):
    with path.open('xb') as f:
        f.write(p.canonical(record))


def source_pin():
    paths = {Path(m.__file__).resolve() for key, m in list(sys.modules.items())
             if key.startswith(('src.', 'experiments.')) and getattr(m, '__file__', None)}
    paths.update([Path(__file__).resolve(), NOTE, CRAFT / 'data.yaml'])
    paths.update(CRAFT.glob('*.py'))
    paths.update(ASSETS.glob('*.png'))
    return {str(f): p.digest(f.read_bytes()) for f in sorted(paths)}


def groups(root):
    """New namespaces and seed range. Matched direct access has the same geometry."""
    specs = [(role, slot, n) for role, n in [('fit', 12), ('qualify', 48), ('ability', 12)]
             for slot in SLOTS] + [('probe', q, 13) for q in QUESTIONS]
    groups = {}
    for group, (phase, key, count) in enumerate(specs):
        slot = QUESTIONS[key][0] if phase == 'probe' else key
        role = {'fit': p.SUPPORT, 'qualify': p.QUALIFICATION}.get(phase, p.COMPOSITION)
        rows = []
        for n in range(count):
            seed = 1800000000 + ROOTS.index(root)*100000 + group*1000 + n
            rotation = (n if phase == 'fit' else n//4 + ROOTS.index(root)) % 4
            twist = (n//4 if phase == 'fit' else n//16 if phase == 'qualify' else n) % 3
            stock = [0, 0, int(slot == 'stone_far'), 0]
            if phase == 'probe':
                stock = QUESTIONS[key][2]
            # The extra edge markers are outside the shortest material/table paths.
            tiles = [(0, -1, 'table'), (2, twist-1, 'stone'), (-2, 1-twist, 'tree')]
            row = rgb.layouts.row_for(root, role, slot, n, seed, twist, rotation, n % 4,
                                      stock, tiles, None, 'dual-dev-v1',
                                      [(-3, -3, 'water'), (3, 3, 'water'), (-3, 3, 'water'),
                                       (3, -3, 'water'), (3, 2, 'water')])
            row['scene_id'] = f'dual-dev-v1/{root}/{phase}/{key}/{n}'
            rows.append(row)
        groups[phase+'/'+key] = rows
        if phase == 'probe':
            direct = []
            for row in rows:
                stock = row['start'].copy()
                stock[SLOTS.index(slot)] += 1
                direct.append(dict(row, start=stock, scene_id=row['scene_id']+'/provided'))
            groups['provided/'+key] = direct
    return groups


def roster(backend, ground):
    all_groups = {str(root): groups(root) for root in ROOTS}
    rows = [r for g in all_groups.values() for k, v in g.items()
            if not k.startswith('provided/') for r in v]
    check(len(rows) == 732 and all(len({r[k] for r in rows}) == len(rows)
                                   for k in ('seed', 'family', 'scene_id')), 'development identity collision')
    if backend == 'native':
        first = rgb.fingerprints(rows, ASSETS)
    else:
        first = {r['scene_id']: p.digest(public.Virtual(r, r['role'], e.Budget(), 12,
                                                       ground).public.rgb.tobytes()) for r in rows}
        check(len(set(first.values())) == len(rows), 'virtual RGB collision')
    for g in all_groups.values():
        for key in QUESTIONS:
            for row in g['provided/'+key]:
                # Same paired fixture. Virtual RGB does not display inventory.
                digest = (p.digest(rgb.frame(row, ASSETS).tobytes()) if backend == 'native'
                          else first[row['scene_id'].removesuffix('/provided')])
                check(backend != 'native' or digest not in first.values(), 'direct access RGB overlap')
                first[row['scene_id']] = digest
    return dict(backend=backend, groups=all_groups, first=first)


def train(root, slot, rows, first, ground, factory, ledger, dest):
    seed = 1900000000 + 10*ROOTS.index(root) + SLOTS.index(slot)
    budget = e.Budget(ledger)
    with kernel.scope(first, support=True):
        samples, trials = dev.support(rows, budget, factory, ground, {})
        check(len(samples) and all(t['status']=='success' for t in trials), 'failed support')
        torch.manual_seed(seed)
        before = e.FrozenPolicy(e.freeze(public.new_model('cpu')))
        check(kernel.base.ADAPT_LR == .018, 'optimizer')
        after = e.fit(samples, seed, budget, 'cpu', steps=48)
        for actor in [before, after]:
            path = dest/(actor.sha256+'.pt')
            if not path.exists():
                path.write_bytes(actor.data)
    return dict(seed=seed, samples=len(samples), optimizer='Adam', lr=.018, trials=trials,
                counts=budget.rows(), cold=before.sha256, trained=after.sha256)


def test_action(ep, item):
    """One experimental submission, including lack-of-resource controls.

    This is not a request to a production craft module. The public action is
    allowed even if it does nothing, and must be backed by a real transition.
    """
    old = ep.state
    check(public.near_table(e.tiles(old)) and old['inventory']['health']==9 and
          len(ep.steps)<ep.limit, 'invalid test start')
    action = e.CRAFT[item]
    obs, ach, done = ep.budget.call(ep.row['role'], 'step', ep.row['scene_id'],
                                   lambda: ep.environment.step(action), action=action)
    new = e.packet(obs, ep.ground, old['heading'])
    ep.observations.append(new)
    ep.steps.append(dict(action=action, goal='experimental_submit', weights=None, achievement=ach, done=done))
    delta = new['inventory'][item] - old['inventory'][item]
    check(delta in (0, 1) and ach[item] == delta and new['inventory']['health']==9, 'submit disagreement')
    return delta


def episode(row, actor, item, ground, factory, budget, provided=False):
    slot = row['slot']
    goal = p.GOALS[slot]
    ep = x.Episode.open(row, budget, factory, ground, 24 if item else 12)
    initial = ep.state['inventory']
    check([initial[k] for k in e.ITEMS[:4]] == row['start'], 'inventory mismatch')
    if provided:
        result = test_action(ep, item)
        return dict(ep.receipt(), status='provided', outcome=result)
    if item:
        check(initial[goal] == 0 and test_action(ep, item) == 0 and ep.state['inventory'] == initial,
              'missing material control changed')
    if actor == 'rule':
        status = 'timeout'
        for _ in range(12):
            s = ep.state
            action = bfs(public.Public(None, s['inventory']), e.tiles(s), goal, s['heading'])
            if action is None:
                status = 'no_route'
                break
            check(not ep.advance(action, goal, None, None), 'rule contract')
            if ep.state['inventory'][goal] > initial[goal]:
                status = 'success'
                break
    else:
        status = x.travel(ep, slot, actor, 12)['status']
    reached = status == 'success'
    outcome = None
    if reached:
        check(ep.steps[-1]['achievement'][goal] == 1 and ep.state['inventory'][goal] == 1, 'not acquired')
    if reached and item:
        while len(ep.steps) < 23 and not public.near_table(e.tiles(ep.state)):
            s = ep.state
            move = bfs(public.Public(None, s['inventory']), e.tiles(s), item, s['heading'])
            if move is None:
                break
            check(move < 4 and not ep.advance(move, item, None, None), 'return action')
        if public.near_table(e.tiles(ep.state)):
            expected = dict(initial, **{goal: 1})
            check(ep.state['inventory'] == expected, 'contaminated test')
            outcome = test_action(ep, item)
        else:
            status = 'no_return'
    return dict(ep.receipt(), status=status, outcome=outcome, acquired=reached)


def measure(rows, actor, item, ground, factory, ledger, provided=False):
    budget = e.Budget(ledger)
    trials = [episode(r, actor, item, ground, factory, budget, provided) for r in rows]
    return dict(trials=trials, counts=budget.rows())


def run_stage(stage, backend, plan, ground, dest, fit, qual, saved=None):
    results = {}
    events = []
    journal = None if saved else (dest/'events.jsonl').open('xb', buffering=0)

    def ledger(event):
        journal.write(p.canonical(event)+b'\n')
        events.append(event)

    def factory(key):
        if saved:
            return replay.Readback(saved[key]['trials'])
        if backend == 'native':
            return public.Native
        return lambda r, role, budget, limit: public.Virtual(r, role, budget, limit, ground)

    def load(key, mode):
        sha = fit[key][mode]
        data = (dest.parent/'fit'/(sha+'.pt')).read_bytes()
        check(p.digest(data) == sha, 'weight SHA')
        return e.FrozenPolicy(data)

    first = plan['first']
    with override(p, {'DEV_ROOTS': ROOTS}):
        for root in ROOTS:
            g = plan['groups'][str(root)]
            actors = {}
            bank = e.SkillBank()
            for slot in SLOTS:
                key = f'{root}/{slot}'
                if stage == 'fit':
                    results[key] = train(root, slot, g['fit/'+slot], first, ground, factory(key), ledger, dest)
                    continue
                with kernel.scope(first):
                    trained = load(key, 'trained')
                    if stage == 'qualify':
                        rec = dev.qualification(g['qualify/'+slot], slot, trained, {}, factory(key), ground,
                                                None if saved else ledger)
                        if saved:
                            rec['producer_pid'] = saved[key]['producer_pid']
                        results[key] = rec
                    else:
                        accepted = bank.register(slot, trained, qual[key])
                        cold = load(key, 'cold')
                        actors[slot] = {'cold': cold, 'licensed': trained if accepted else cold, 'rule': 'rule'}
            if stage != 'measure':
                continue
            with kernel.scope(first):
                for name, rows in g.items():
                    phase, target = name.split('/')
                    if phase in ('fit', 'qualify'):
                        continue
                    provided = phase == 'provided'
                    slot, item = (target, None) if phase == 'ability' else QUESTIONS[target][:2]
                    modes = {'direct': None} if provided else actors[slot]
                    for mode, actor in modes.items():
                        key = f'{root}/{name}/{mode}'
                        results[key] = measure(rows, actor, item, ground, factory(key),
                                               None if saved else ledger, provided)
                        if actor and mode != 'rule':
                            check(actor.unchanged(), 'online update')
    if journal:
        journal.close()
    return results


def audit_counts(path, records, rows, first, ground):
    events = [json.loads(line) for line in path.read_bytes().splitlines()]
    check(len(events)%2==0, 'torn journal')
    actions, calls, updates = [], Counter(), Counter()
    for a, b in zip(events[::2], events[1::2], strict=True):
        check(a['event']=='begin' and b==dict(a,event='finish'), 'unbalanced operation')
        if a['kind']=='step':
            actions.append((a['scene'], a['action']))
        if a['kind']=='update':
            updates[a['scene']]+=1
        calls[a['role'],a['kind']]+=1
    expected = Counter()
    trials = []
    for k in sorted(records):
        expected.update(replay.counts(records[k]['counts']))
        trials.extend(records[k]['trials'])
    check(expected==calls, 'counter disagreement')
    check(Counter(actions)==Counter((t['scene_id'],step['action']) for t in trials for step in t['trace']),
          'action ledger')
    for t in trials:
        row = rows[t['scene_id']]
        check((t['role'], t['seed'], t['family'], t['preset_heading']) ==
              (row['role'], row['seed'], row['family'], row['facing']), 'trace identity')
        check(t['observations'][0]['rgb_sha256']==first[t['scene_id']] and
              len(t['observations'])==len(t['trace'])+1, 'trace length')
        for state in t['observations']:
            check(e.packet(replay.decode(state),ground,state['heading'])==state, 'frame grounding')
    if updates:
        check(updates == Counter({str(t['seed']):48 for t in records.values()}), 'optimizer records')
    return dict(steps=len(actions), updates=sum(updates.values()), episodes=len(trials))


def execute(backend, stage):
    check(backend in ('synthetic','native') and stage in STAGES and Path.cwd()==BASE, 'stage identity')
    check(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and metadata.version('crafter')=='1.8.3', 'CPU only')
    check(Path(__file__).resolve().parent == BASE/'experiments', 'binding requires canonical runner')
    directory = OUT/backend
    dest = directory/stage
    dest.mkdir(parents=True, exist_ok=False)
    scratch = BASE/'tmp'/f'dual-dev-{backend}-{stage}-{os.getpid()}'
    scratch.mkdir()
    os.environ['TMPDIR'] = str(scratch)
    prior = [directory/s for s in STAGES[:STAGES.index(stage)]]
    if backend=='native':
        prior.append(OUT/'synthetic'/'audit')
    landlock([BASE/'experiments', BASE/'src', SOURCE/'experiments', SOURCE/'src', NOTE,
              Path(sys.prefix), Path('/usr'), Path('/etc'), Path('/proc'), Path('/dev/urandom'), *prior],
             [dest, scratch, Path('/dev/null')])
    start = monotonic()
    info = public.pre.setup_torch(20261231,'cpu')
    info.update(python=sys.version, torch=str(torch.__version__), platform=platform.system(),
                crafter=metadata.version('crafter'), pid=os.getpid(), backend=backend, stage=stage)
    binding = source_pin()
    save(dest/'binding.json', binding)
    pin = p.digest(p.canonical(binding))
    ground = public.Ground(ASSETS)
    if backend == 'native':
        gate = json.loads((OUT/'synthetic/audit/done.json').read_bytes())
        check(gate['pin']==pin and gate['stage']=='audit' and gate['backend']=='synthetic', 'synthetic gate')
    data = {}
    prior_pids = []
    for s in STAGES[:STAGES.index(stage)]:
        meta = json.loads((directory/s/'done.json').read_bytes())
        check(meta['pin']==pin and meta['stage']==s and meta['backend']==backend, 'phase drift')
        prior_pids.append(meta['pid'])
        data[s] = p.read(directory/s/'records.json',meta['sha'])
        if s!='plan':
            check(p.digest((directory/s/'events.jsonl').read_bytes())==meta['events'], 'ledger drift')
    if stage=='plan':
        results = roster(backend, ground)
    elif stage=='audit':
        check(len(set(prior_pids))==4, 'independent stages')
        plan = data['plan']
        check(plan==roster(backend,ground), 'population changed')
        rows = {r['scene_id']:r for g in plan['groups'].values() for batch in g.values() for r in batch}
        results = {}
        for s in ('fit','qualify','measure'):
            old = data[s]
            results[s] = audit_counts(directory/s/'events.jsonl',old,rows,plan['first'],ground)
            if s=='fit':
                check(results[s]['updates']==384, 'fit count')
                with override(p, {'DEV_ROOTS': ROOTS}), kernel.scope(plan['first'], support=True):
                    for key, rec in old.items():
                        root, slot = key.split('/')
                        batch, trials = dev.support(plan['groups'][root]['fit/'+slot],e.Budget(),
                                                    replay.Readback(rec['trials']),ground,{})
                        check(trials==rec['trials'] and len(batch)==rec['samples'], 'support replay')
            else:
                rebuilt = run_stage(s,backend,plan,ground,dest,data['fit'],data['qualify'],old)
                check(rebuilt==old, 'policy or qualification replay')
        check(sum(r['steps'] for r in results.values())<=20604, 'development bound')
    else:
        results = run_stage(stage,backend,data['plan'],ground,dest,data.get('fit'),data.get('qualify'))
        info['events'] = p.digest((dest/'events.jsonl').read_bytes())
    save(dest/'records.json', results)
    info.update(seconds=monotonic()-start, pin=pin, sha=p.digest((dest/'records.json').read_bytes()))
    save(dest/'done.json',info)
    print(stage, pin, round(info['seconds'],2), results if stage=='audit' else len(results))


if __name__ == '__main__':
    execute(*sys.argv[1:])
