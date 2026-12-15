"""CPU-only paired budget challenge using independently qualified frozen Modules."""
from collections import Counter
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from time import monotonic
import os

from experiments import crafter_knowledge_skill_bridge_v2_dev3_synthetic as synthetic

p, e, kernel, files = synthetic.p, synthetic.e, synthetic.kernel, synthetic.files
PROFILE = 'detour-sequence'
BASELINE = synthetic.ROOT.parent / 'development-v3-cpu-detour-v1'
OUTPUT = synthetic.ROOT.parent / 'development-v3-cpu-witness-budget-v1'
CONFIG = p.CONFIG / f'{p.NAME}_development_v3_cpu_witness_budget_v1.json'
AUTHORIZATION = dict(path=f'configs/{p.NAME}_development_v3_sandbox_execution_v1.json',
                     sha256='fe5658eda3d9abfc1b2137b793fd7753f60d20621a14681d3ff1e1bd4b01201a')
BASELINE_SEAL = '9bad5e232205815e538f601a49d2042489dbdd1ee9bd3b912ce384bf54128e9e'
BASELINE_AUDIT = '367b5c81e3113ddb8a21ecde61e77f31491e43e79a6c204786678383a4eb5f2a'


def check_config(data):
    p.require(data == dict(schema='crafter_knowledge_skill_bridge_v2_dev3_cpu_witness_budget_v1',
              scope='synthetic_development_only', native_execution_authorized=False,
              manifest=synthetic.MANIFEST, frozen_baseline_seal_sha256=BASELINE_SEAL,
              frozen_baseline_audit_sha256=BASELINE_AUDIT, witness=dict(time_units=10, grass_entry_time_surcharge=1),
              cross_material=dict(time_units=14, counterbalanced_allowance=1),
              cross_allowance_assignment='preset_heading == (development_root_index + scene_number // 4) % 4',
              primitive_env_step_cap=24, request_env_step_cap=12, unit_execution_order='development_roots_then_arms',
              policy_and_registry_changes=False, retrain_or_requalify=False), 'fixed CPU witness configuration')


def cost_rule(row):
    p.require(row['root'] in p.DEV_ROOTS and row['role'] == p.COMPOSITION and row['kind'] in p.STRATA,
              'development composition only')
    if row['kind'] == p.STRATA[0]:
        return 10, 1
    heading = (p.DEV_ROOTS.index(row['root']) + row['number'] // 4) % 4
    return 14 + (row['facing'] == heading), 0


def action_time(state, action, grass_extra):
    grass = (grass_extra and type(action) is int and 0 <= action < 4
             and e.tiles(state).get(kernel.DIRS[action]) == 'grass')
    return 1 + (grass_extra if grass else 0)


def composition(row, arm, view, bank, direct, budget, factory, ground):
    time_limit, grass_extra = cost_rule(row)
    episode = e.ActiveEpisode.open(row, budget, factory, ground, 24)
    native_advance = episode.advance
    elapsed = 0

    def advance(action, goal, weights, rule):
        nonlocal elapsed
        charge = action_time(episode.state, action, grass_extra)
        if elapsed + charge > time_limit:
            return 'task_time_budget'
        offset = len(episode.steps)
        reason = native_advance(action, goal, weights, rule)
        if len(episode.steps) > offset:
            elapsed += charge
        return reason

    episode.advance = advance
    requests = []
    status = 'unavailable'
    while elapsed < time_limit and len(episode.steps) < 24:
        remaining = min(24 - len(episode.steps), time_limit - elapsed)
        if arm == 'A':
            slot, rule, module, actor, reserve = 'chain', None, None, direct, remaining
        else:
            slot, rule = e.proposal(view, episode.state)
            reserve = min(12, remaining)
            module, actor = bank.query(arm, slot, episode.state, reserve)
        metadata = dict(module_id=module.module_id if module else None, selected_spi=module.spi_id if module else None,
                        mechanism_id=rule['id'] if rule else None)
        begin = elapsed
        if actor is None:
            requests.append(dict(metadata, slot=slot, goal='chain' if arm == 'A' else p.GOALS[slot],
                                 offset=len(episode.steps), reserve=reserve, weights=None, gradient_updates=0,
                                 status='unavailable', steps=0, task_time=0))
            break
        segment = e.travel(episode, slot, actor, reserve, rule)
        status = segment['status']
        if status in ('module_deadline', 'success') and elapsed == time_limit and (
                status != 'success' or segment['goal'] not in ('chain', 'stone_pickaxe')):
            status = 'task_time_budget'
            if segment['status'] == 'module_deadline':
                segment['status'] = status
        requests.append(dict(segment, **metadata, task_time=elapsed - begin))
        if status != 'success' or segment['goal'] in ('chain', 'stone_pickaxe'):
            break
        status = 'module_deadline'
    success = status == 'success' and episode.state['inventory']['stone_pickaxe'] > episode.observations[0]['inventory']['stone_pickaxe']
    return dict(episode.receipt(), root=row['root'], arm=arm, kind=row['kind'], requests=requests,
                success=success, reason=None if success else status, fallback_calls=0,
                task_time_limit=time_limit, task_time=elapsed, grass_entry_time_surcharge=grass_extra)


def baseline():
    auth = p.read_pin(AUTHORIZATION)
    p.require(not auth['admission']['formal_execution_authorized'], 'development-only admission')
    seal = p.read(BASELINE / 'units.json', BASELINE_SEAL)
    report = p.read(BASELINE / 'independent-audit.json', BASELINE_AUDIT)
    p.require(report['handoff_profile'] == PROFILE and report['gate']['slot_qualification_passed']
              and report['seal']['sha256'] == BASELINE_SEAL and report['gate']['independently_audited'],
              'independently qualified baseline')
    units = [p.read_pin(ref) for ref in seal['units']]
    p.require([(unit['root'], unit['arm']) for unit in units] == [(root, a) for root in p.DEV_ROOTS for a in p.ARMS],
              'baseline must be a complete ordered development matrix')
    return list(zip(seal['units'], units, strict=True))


def weight_blob(root, arm, sha):
    return files.weight_blob(BASELINE / 'weights' / str(root) / arm, sha)


def terminal_only(source, rows, views, ground):
    root, arm = source['root'], source['arm']
    bank, budget = e.SkillBank(), e.Budget()
    for slot in p.SLOTS:
        if slot in source['qualifications']:
            q = source['qualifications'][slot]
            actor = e.FrozenPolicy(weight_blob(root, arm, q['weights']))
            old_slot = 'wood_open' if ['wood_open', slot] in source['extensions'] else None
            bank.register(slot, actor, q, old_slot=old_slot)
    reconstructed = {key: dict(sha256=actor.sha256, module_id=module.module_id)
                     for key, (module, actor) in bank.entries.items()}
    p.require(reconstructed == source['registered'] and sorted(bank.extensions) == list(map(tuple, source['extensions'])),
              'same frozen Module registry')
    direct = e.FrozenPolicy(weight_blob(root, arm, source['direct'])) if source['direct'] else None
    factory = partial(synthetic.factory, ground)
    terminal = [composition(row, arm, views[root][arm], bank, direct, budget, factory, ground)
                for row in p.role_rows(rows, root, p.COMPOSITION)]
    readback_costs = [row for row in source['costs'] if row['role'] != p.COMPOSITION] + budget.rows()
    return dict(source, terminal=terminal, costs=readback_costs, new_costs=budget.rows())


def pinned_inputs():
    return dict(config=files.entry.pin(CONFIG), source=files.entry.pin(Path(__file__)),
                baseline=files.entry.pin(BASELINE / 'units.json'), baseline_audit=files.entry.pin(BASELINE / 'independent-audit.json'),
                authorization=AUTHORIZATION, manifest=synthetic.MANIFEST)


def summary(units):
    physical = Counter()
    used = Counter()
    modes = Counter()
    for unit in units:
        for row in unit['new_costs']:
            physical[row['kind']] += row['count']
        for row in unit['terminal']:
            p.require(len(row['trace']) <= row['task_time'] <= row['task_time_limit'], 'terminal task time overrun')
            used[row['arm'], row['kind']] += row['task_time']
            modes[row['arm'], row['kind'], row['reason'] or 'success'] += 1
    return dict(new_virtual_budget=dict(physical),
                task_time=[[*parts, n] for parts, n in sorted(used.items())],
                outcomes=[[*parts, n] for parts, n in sorted(modes.items())])


def audit_worker(location, seal_pin, first):
    synthetic.cpu()
    seal = p.read_pin(seal_pin)
    p.require(seal['inputs'] == pinned_inputs(), 'experiment pins changed')
    units = [p.read_pin(ref) for ref in seal['units']]
    immutable = set(units[0]) - {'terminal', 'costs', 'new_costs', 'composition_pid', 'source'}
    for actual, (pin, old) in zip(units, baseline(), strict=True):
        p.require(set(old) == immutable | {'terminal', 'costs'} and all(actual[k] == old[k] for k in immutable)
                  and actual['source'] == pin,
                  'frozen qualification, optimizer or retention record changed')
        p.require(actual['composition_pid'] != os.getpid(), 'composition and audit must be independent')
    with synthetic.scope(first, PROFILE), kernel.dev2.override(e, {'composition': composition}), \
         kernel.dev2.override(e.public, {'Native': synthetic.deny_native}):
        report = kernel.assess(units, p.read_pin(synthetic.MANIFEST), p.projections(), weight_blob,
                               e.public.Ground(synthetic.ASSETS), first)
    files.commit(location / 'independent-audit.json', dict(report, **summary(units),
                 seal=seal_pin, synthetic=True, native_allowed=False, original_qualification_replayed=True))


def run():
    synthetic.cpu()
    check_config(files.read(CONFIG))
    sources = baseline()
    rows = kernel.audit.validate_manifest(p.read_pin(synthetic.MANIFEST))
    views = p.projections()
    ground = e.public.Ground(synthetic.ASSETS)
    first = synthetic.first_frames(rows, ground)
    p.require(len(set(first.values())) == len(rows), 'unique first frames required')
    OUTPUT.mkdir(parents=True, exist_ok=False)
    start = monotonic()
    inputs = pinned_inputs()
    files.commit(OUTPUT / 'candidate.json', inputs)
    refs = []
    with synthetic.scope(first, PROFILE), kernel.dev2.override(e.public, {'Native': synthetic.deny_native}):
        for pin, unit in sources:
            result = terminal_only(unit, rows, views, ground)
            path = OUTPUT / f"{unit['root']}-{unit['arm']}.json"
            files.commit(path, dict(result, source=pin, composition_pid=os.getpid()))
            refs.append(files.entry.pin(path))
    seal = OUTPUT / 'units.json'
    files.commit(seal, dict(inputs=inputs, units=refs))
    process = get_context('spawn').Process(target=audit_worker, args=(OUTPUT, files.entry.pin(seal), first))
    process.start()
    process.join(240)
    if process.is_alive():
        process.terminate()
        process.join(15)
        raise RuntimeError('independent CPU audit timeout')
    p.require(process.exitcode == 0, 'independent CPU audit failed')
    audit = files.read(OUTPUT / 'independent-audit.json')
    files.commit(OUTPUT / 'completion.json', dict(passed=audit['gate']['passed'], audit=files.entry.pin(OUTPUT / 'independent-audit.json'),
                 units=16, episodes=384, seconds=monotonic() - start, native_constructs=0, native_steps=0, updates=0))


if __name__ == '__main__':
    run()
