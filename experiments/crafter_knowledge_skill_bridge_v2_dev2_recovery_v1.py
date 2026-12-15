"""Manually resumed development-v2 recovery with journaled per-unit admission."""
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import argparse
import fcntl
import json
import os
import sys
import tempfile

from experiments import crafter_knowledge_skill_bridge_v2_dev2_entry as dev2

entry, p = dev2.entry, dev2.p
MODULE = f'experiments.{p.NAME}_dev2_recovery_v1'
BINDING = p.CONFIG / f'{p.NAME}_development_v2_recovery_execution_v1.json'
NAME = 'development-v2-recovery01'
OUT, LOG, WEIGHTS = (p.ROOT / folder / p.SLUG / NAME
                     for folder in ('results', 'logs', 'checkpoints'))
ORIGINAL = 'development-v2'
BINDING_PIN = {'path': str(dev2.BINDING.relative_to(p.ROOT)),
               'sha256': 'a8a6663cb25f548cda665875a656cc4aca8ea3c62c94f441ab420b7339a4ddf7'}
INDEX = {'path': 'docs/evidence/crafter-knowledge-skill-bridge-v2-dev2-interruption-index-2026-12-09.json',
         'sha256': '39d37299cdbf982586593c7ec5c831df6a4d8a0aada407d9f39a03186e0e1602'}
REPORT = {'path': 'docs/crafter-knowledge-skill-bridge-v2-dev2-interruption-2026-12-09.md',
          'sha256': '57bca0c4dad2b12d29fef4f6eee4dca1cd45579f7c45e4cb6f5e06044d4f0536'}
ORDER = tuple(f'{root}/{arm}' for i, root in enumerate(p.DEV_ROOTS)
              for arm in p.ARMS[i:] + p.ARMS[:i])
KEYS = ('step', 'total_updates', 'trial', 'construct', 'reset', 'rebuild')
UNIT = dict(zip(KEYS, (5088, 384, 400, 400, 400, 400), strict=True))
CAPS = dict(zip(KEYS, (81408, 6144, 6400, 6400, 6400, 6400), strict=True))
SOURCE = {
    f'experiments/{p.NAME}_dev2_recovery_v1.py',
    f'tests/test_{p.NAME}_dev2_recovery_v1.py',
}
GOVERNANCE = 'docs/crafter-knowledge-skill-bridge-v2-development-recovery-governance-2026-12-09.md'
REGRESSION = f'logs/{p.SLUG}/development-v2-recovery-cpu-preparation-v1/regression.xml'
KINDS = {'trial', 'construct', 'reset', 'rebuild', 'step', 'update', 'prior_update'}


def path_of(ref):
    path = p.ROOT / ref['path']
    p.require(not Path(ref['path']).is_absolute() and path.is_relative_to(p.ROOT)
              and path.resolve() == path, 'canonical repository path required')
    return path


def verify(ref):
    path = path_of(ref)
    p.require(entry.pin(path) == ref, f'evidence digest mismatch: {path}')
    return path


def cohort(data, expected):
    base = p.read_pin(BINDING_PIN)
    spec = data['recovery']
    p.require(set(data) == set(base) | {'recovery'} and all(data[k] == v for k, v in base.items()),
              'development-v2 scientific and hardware binding drift')
    p.require(spec['prior_binding'] == BINDING_PIN and spec['interruption_index'] == INDEX
              and spec['interruption_report'] == REPORT and spec['module'] == MODULE
              and spec['namespace'] == NAME and spec['manual_restart_only'] is True
              and spec['formal_access'] is False and spec['project_caps'] == CAPS
              and spec['unit_caps'] == UNIT and spec['order'] == list(ORDER)
              and spec['retained'] == list(ORDER[:9]) and spec['pending'] == list(ORDER[9:]),
              'signed development recovery scope')
    refs = spec['sources']
    p.require(len(refs) == len(SOURCE) and {ref['path'] for ref in refs} == SOURCE
              and spec['governance']['path'] == GOVERNANCE and spec['cpu_regression']['path'] == REGRESSION,
              'explicit recovery source closure')
    for ref in (*refs, REPORT, spec['cpu_regression'], spec['governance']):
        verify(ref)
    index = p.read_pin(INDEX)
    p.require(index['run_binding'] == BINDING_PIN and index['cohort_order'] == list(ORDER)
              and set(index['retained']) == set(ORDER[:9]) and index['partial_unit'] == ORDER[9]
              and index['unstarted'] == list(ORDER[10:]) and not index['global_seal']
              and not index['development_gate_evaluated'] and not index['independent_CPU_effect_audit']
              and index['formal_payload_reads_in_readback'] == 0
              and entry.pin(BINDING)['sha256'] == expected, 'signed interrupted cohort')
    return index


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def mkdir(path):
    p.require(path.resolve() == path, 'recovery directory cannot be a symlink')
    if path.is_dir():
        return
    mkdir(path.parent)
    path.mkdir(exist_ok=True)
    sync_dir(path.parent)


def commit(path, value):
    """Durable immutable receipt even after interruption before publishing its link."""
    payload = p.canonical(value) + b'\n'
    fd, staged = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(staged, path)
        sync_dir(path.parent)
    finally:
        os.unlink(staged)
    return p.digest(payload)


def journal(path):
    append = entry_append(path)

    def record(event):
        append(event)
        if event['sequence'] == 1 and event['event'] == 'begin':
            sync_dir(path.parent)
    return record


entry_append = entry.append_file


def read(path):
    p.require(path.resolve() == path, 'artifact symlink forbidden')
    return json.loads(path.read_bytes())


def budget(raw):
    return {k: (raw.get('update', 0) + raw.get('prior_update', 0)
                if k == 'total_updates' else raw.get(k, 0)) for k in KEYS}


def add_rows(rows):
    result = Counter()
    for row in rows:
        result.update(row)
    return dict(result)


def total(complete, interrupted, pending):
    lower = add_rows([*complete, *(row['lower'] for row in interrupted)])
    upper = add_rows([*complete, *(row['upper'] for row in interrupted)])
    reserved = {key: upper.get(key, 0) + pending * UNIT[key] for key in KEYS}
    return dict(completed_and_interrupted_lower=lower, completed_and_interrupted_upper=upper,
                with_remaining_unit_reservations=reserved,
                caps=CAPS, within_cap=all(reserved[k] <= CAPS[k] for k in KEYS))


def ledger_prefix(path):
    """Charge all durable starts and disclose any operation lacking completion."""
    began, finished = Counter(), Counter()
    dangling = None
    clean = True
    if path.is_file():
        p.require(path.resolve() == path, 'journal symlink forbidden')
        for i, line in enumerate(path.read_bytes().splitlines(keepends=True)):
            try:
                row = json.loads(line)
                event = row.pop('event')
                p.require(line.endswith(b'\n') and row['kind'] in KINDS and row['role'] in p.ROLES
                          and row['sequence'] == i // 2 + 1, 'journal sequence')
                if i % 2 == 0:
                    p.require(event == 'begin' and dangling is None, 'journal begin')
                    began[row['kind']] += 1
                    dangling = row
                else:
                    p.require(event == 'finish' and dangling == row, 'journal finish')
                    finished[row['kind']] += 1
                    dangling = None
            except (ValueError, KeyError, TypeError, AttributeError):
                clean = False
                break
    return dict(began=dict(began), finished=dict(finished), unknown_completion=dangling,
                uncertain_tail=not clean)


def interrupted_cost(unit):
    if not unit.exists():
        return dict(lower=budget({}), upper=budget({}), journals={})
    p.require(unit.resolve() == unit, 'interrupted directory symlink')
    paths = [unit / 'physical.jsonl', *(unit / f'qualification-{slot}' / 'physical.jsonl'
                                       for slot in (*p.SLOTS, 'chain'))]
    found = {str(path.relative_to(unit)): dict(pin=entry.pin(path), **ledger_prefix(path))
             for path in paths if path.is_file()}
    lower = budget(add_rows(log['finished'] for log in found.values()))
    upper = budget(add_rows(log['began'] for log in found.values()))
    p.require(all(lower[k] <= upper[k] <= UNIT[k] for k in KEYS), 'interrupted unit exceeded original caps')
    if any(log['uncertain_tail'] for log in found.values()):
        upper = UNIT.copy()
    return dict(lower=lower, upper=upper, journals=found)


def role_counts(rows):
    return entry.audit.counts(rows)


def checked_unit(unit, weights, key, launch_pin, binding_sha, historical=None):
    launch = p.read_pin(launch_pin)
    claim_sha = launch_pin['sha256']
    p.require(launch['binding_sha256'] == binding_sha and entry.dev.gpu_admitted(launch['gpu']),
              'worker launch device contract')
    if historical:
        for ref in (historical['receipt'], historical['device'], historical['physical'],
                    *(ref for group in historical['qualification'].values() for ref in group.values())):
            p.require(path_of(ref).is_relative_to(unit), 'retained evidence outside approved unit')
            verify(ref)
    u = read(unit / 'receipt.json')
    root, arm = key.split('/')
    d = read(unit / 'device.json')
    p.require(u['root'] == int(root) and u['arm'] == arm and d['pid'] == u['producer_pid']
              and d['binding_sha256'] == binding_sha and d['launch_sha256'] == claim_sha
              and d['physical_uuid'] == p.UUID and d['device'] == 'cuda:0' and d['deterministic'] is True
              and d['threads'] == 1 and d['precision'] == 'float32', 'root/arm and worker provenance')
    physical = entry.ledger_counts(unit / 'physical.jsonl')
    p.require(set(u['qualifications']) <= {*p.SLOTS, 'chain'}, 'qualification slots')
    if historical:
        p.require(set(historical['qualification']) == set(u['qualifications']), 'retained qualification set')
    for slot, qualified in u['qualifications'].items():
        folder = unit / f'qualification-{slot}'
        job = read(folder / 'job.json')
        receipt = read(folder / 'receipt.json')
        p.require(receipt.pop('job_sha256') == entry.pin(folder / 'job.json')['sha256'] and receipt == qualified
                  and job['binding_sha256'] == binding_sha and job['root'] == u['root'] and job['arm'] == arm
                  and job['slot'] == slot and job['parent_pid'] == u['producer_pid'], 'qualification provenance')
        for digest in (job['weights'], *job['upstream'].values()):
            weight_blob(weights, digest)
        counts = entry.ledger_counts(folder / 'physical.jsonl')
        p.require(counts == role_counts(receipt['counts']), 'qualification ledger mismatch')
        physical.update(counts)
    p.require(physical == role_counts(u['costs']) and len(u['terminal']) == 24, 'complete unit ledger')
    merged = Counter()
    for (_, kind), count in physical.items():
        merged[kind] += count
    if historical:
        p.require(all(merged[k] == n for k, n in historical['counts'].items()), 'retained counters drift')
    costs = budget(merged)
    p.require(all(0 <= costs[k] <= UNIT[k] for k in KEYS), 'unit cap')
    return u, dict(key=key, receipt=entry.pin(unit / 'receipt.json'), launch=launch_pin,
                   binding_sha256=binding_sha, counts=costs)


def weight_blob(directory, digest):
    p.require(isinstance(digest, str) and len(digest) == 64
              and all(c in '0123456789abcdef' for c in digest), 'immutable weight key')
    path = directory / f'{digest}.pt'
    p.require(path.resolve() == path, 'checkpoint symlink forbidden')
    payload = path.read_bytes()
    p.require(p.digest(payload) == digest, 'checkpoint digest')
    return payload


def launch_path(number):
    return LOG / 'attempts' / number / 'launch.json'


def unit_dirs(record, branch='attempts'):
    number, key = record['attempt'], record['key']
    return tuple(path / branch / number / key for path in (OUT, WEIGHTS))


def archive(record):
    active, archived = unit_dirs(record), unit_dirs(record, 'interrupted')
    for before, after in zip(active, archived, strict=True):
        p.require(before.resolve() == before and after.resolve() == after, 'interruption archive path')
        if before.exists():
            p.require(not after.exists(), 'interruption archive collision')
            mkdir(after.parent)
            before.rename(after)
            sync_dir(after.parent)
            sync_dir(before.parent)
    return interrupted_cost(archived[0])


def retained(index):
    launch = index['launch']
    verify(launch)
    units = {}
    for key in ORDER[:9]:
        saved = index['retained'][key]
        old_unit, old_weights = (path.with_name(ORIGINAL) / key for path in (OUT, WEIGHTS))
        _, evidence = checked_unit(old_unit, old_weights, key, launch, BINDING_PIN['sha256'], saved)
        units[key] = evidence
    return units


def original_cost(index):
    partial_unit = OUT.with_name(ORIGINAL) / ORDER[9]
    for source in index['partial_sources'].values():
        for name in ('physical', 'job', 'receipt'):
            if name in source:
                ref = source[name]
                p.require(path_of(ref).is_relative_to(partial_unit), 'original partial evidence scope')
                verify(ref)
    return dict(key=ORDER[9], lower=budget(index['partial_costs_lower_bound']), upper=UNIT,
                unknown_completion=index['partial_sources']['wood_second']['in_flight'],
                evidence=INDEX)


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def inventory(index, expected, *, can_archive):
    units = retained(index)
    losses = [original_cost(index)]
    history = []
    attempts = LOG / 'attempts'
    for path in sorted(attempts.glob('*/launch.json')):
        number = path.parent.name
        record = read(path)
        key = record['key']
        p.require(number.isascii() and number.isdigit() and number == f'{int(number):06d}'
                  and record['attempt'] == number and key in ORDER[9:]
                  and record['binding_sha256'] == expected and record['shared_gpu_coexistence'] is True
                  and entry.dev.gpu_admitted(record['gpu']),
                  'recovery launch inventory')
        pending = [item for item in ORDER if item not in units]
        p.require(pending and key == pending[0], 'recovery unit order or duplicate')
        pin = entry.pin(path)
        unit, weights = unit_dirs(record)
        loss_path = path.parent / 'interruption.json'
        end_path = path.parent / 'gpu-end.json'
        end = entry.pin(end_path) if end_path.is_file() else None
        if end:
            snap = p.read_pin(end)
            p.require(snap['index'] == 0 and snap['uuid'] == p.UUID, 'terminal GPU0 identity')
        if (unit / 'receipt.json').is_file():
            p.require(not loss_path.exists(), 'complete and interrupted overlap')
            _, evidence = checked_unit(unit, weights, key, pin, expected)
            units[key] = evidence
        else:
            if not loss_path.exists():
                p.require(can_archive and record['boot_id'] != boot_id(),
                          'incomplete same-boot worker or unaccounted interruption')
                loss = dict(key=key, launch=pin, **archive(record))
                commit(loss_path, loss)
            loss = read(loss_path)
            archived = unit_dirs(record, 'interrupted')[0]
            p.require(not any(folder.exists() for folder in unit_dirs(record))
                      and loss == dict(key=key, launch=pin, **interrupted_cost(archived)),
                      'sealed interruption accounting drift')
            losses.append(loss)
        history.append(dict(launch=pin, gpu_end=end, interruption=entry.pin(loss_path) if loss_path.exists() else None))
    meter = total([u['counts'] for u in units.values()], losses, len(ORDER) - len(units))
    return dict(binding_sha256=expected, units=list(units.values()), interrupted=losses,
                attempts=history, cost=meter)


@contextmanager
def worker_scope(log, out=OUT, weights=WEIGHTS):
    with dev2.full_scope():
        boundary = entry.install_boundary

        def durable_boundary(data, *, writing=(), reading=()):
            for directory in writing:
                for parent in (directory, *directory.parents):
                    if parent in (OUT, LOG, WEIGHTS, p.ROOT):
                        break
                    sync_dir(parent)
            boundary(data, writing=writing, reading=reading)

        with dev2.override(entry, dict(BINDING=BINDING, MODULE=MODULE, LOG=log, OUT=out,
                                      WEIGHTS=weights, install_boundary=durable_boundary,
                                      append_file=journal, atomic=commit)):
            yield


def load(expected):
    with worker_scope(LOG):
        data, _, _ = entry.binding(expected)
    return data, cohort(data, expected)


def audit_worker(expected, seal_sha):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'independent audit hides CUDA')
    job = LOG / 'audits' / os.environ['CRAFT_DEV2_RECOVERY_AUDIT']
    claim = p.read(job / 'launch.json', os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim == dict(supervisor_pid=os.getppid(), binding_sha256=expected,
                           seal_sha256=seal_sha, stage='independent_cpu_audit'), 'audit parent and seal')
    data, index = load(expected)
    seal_path = OUT / 'seal.json'
    sealed = p.read(seal_path, seal_sha)
    current = inventory(index, expected, can_archive=False)
    p.require(sealed == current and [row['key'] for row in sealed['units']] == list(ORDER)
              and sealed['cost']['within_cap'], 'all sixteen intact units required before scoring')
    allowed = [seal_path, job / 'launch.json']
    unit_paths, weights_by_key = {}, {}
    for row in sealed['units']:
        key = row['key']
        path = path_of(row['receipt']).parent
        origin = ORIGINAL if key in ORDER[:9] else NAME + '/attempts/' + path.parent.parent.name
        weights = p.ROOT / 'checkpoints' / p.SLUG / origin / key
        unit_paths[key] = path
        weights_by_key[key] = weights
        allowed.extend([path_of(row['launch']),
                        *(f for f in path.rglob('*') if f.is_file() and f.name != 'worker.log'
                          and 'worker-scratch' not in f.relative_to(path).parts),
                        *weights.glob('*.pt')])
    with worker_scope(job):
        _, manifest, _ = entry.binding(expected)
        entry.install_boundary(data, writing=(job,), reading=allowed)
        units = []
        for row in sealed['units']:
            key = row['key']
            archived, evidence = checked_unit(unit_paths[key], weights_by_key[key], key, row['launch'],
                                               row['binding_sha256'], index['retained'].get(key))
            p.require(evidence == row, 'sealed unit drift')
            units.append(archived)
        device = entry.e.public.pre.setup_torch(20261208, 'cpu')
        result = entry.audit.audit_development(
            units, manifest, p.projections(),
            lambda root, arm, sha: weight_blob(weights_by_key[f'{root}/{arm}'], sha),
            entry.e.public.Ground(Path(data['assets'])))
        commit(job / 'independent-audit.json', dict(
            result, binding_sha256=expected, seal_sha256=seal_sha, device=device,
            physical_cost=sealed['cost'], interrupted_attempts=sealed['interrupted'],
            gpu_attempt_snapshots=sealed['attempts'], shared_gpu_coexistence=True,
            shared_gpu_wall_times_are_exclusive_benchmarks=False, formal_execution_authorized=False))


def child(mode, expected, arguments):
    data = p.read(BINDING, expected)
    cohort(data, expected)
    number = os.environ['CRAFT_DEV2_RECOVERY_ATTEMPT']
    p.require(number.isascii() and number.isdigit() and number == f'{int(number):06d}', 'attempt namespace')
    path = launch_path(number)
    record = p.read(path, os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(record['attempt'] == number and record['binding_sha256'] == expected
              and record['boot_id'] == boot_id() and record['key'] in data['recovery']['pending'],
              'current admitted recovery attempt')
    root, arm = record['key'].split('/')
    out, weights = (base / 'attempts' / number for base in (OUT, WEIGHTS))
    with worker_scope(path.parent, out, weights):
        if mode == 'primary':
            p.require(arguments == [root, arm], 'unit claim mismatch')
            weights_dir = weights / root / arm

            def complete(path, value):
                if path == out / root / arm / 'receipt.json':
                    sync_dir(weights_dir)
                return commit(path, value)

            with dev2.override(entry, {'atomic': complete}):
                entry.primary(expected, int(root), arm)
        else:
            job, digest = arguments
            entry.qualify_worker(expected, Path(job), digest)


def next_dir(parent):
    mkdir(parent)
    used = [int(path.name) for path in parent.iterdir() if path.name.isascii() and path.name.isdigit()]
    path = parent / f'{max(used, default=0) + 1:06d}'
    mkdir(path)
    return path


def finish(expected, data, sealed):
    seal = OUT / 'seal.json'
    if seal.exists():
        p.require(read(seal) == sealed, 'resume must retain the original full seal')
        seal_sha = entry.pin(seal)['sha256']
    else:
        seal_sha = commit(seal, sealed)
    job = next_dir(LOG / 'audits')
    launch_sha = commit(job / 'launch.json', dict(supervisor_pid=os.getpid(), binding_sha256=expected,
                                                seal_sha256=seal_sha, stage='independent_cpu_audit'))
    launch = entry.launch([sys.executable, '-m', MODULE, 'audit', expected, seal_sha],
        console=job / 'audit-worker.log', seconds=data['max_audit_wall_seconds'],
        rss_limit=data['rss_limit_bytes'], environment=dict(
            entry.scoped_env(False), CRAFT_V2_LAUNCH_SHA=launch_sha, CRAFT_DEV2_RECOVERY_AUDIT=job.name))
    audit_pin = entry.pin(job / 'independent-audit.json')
    a = p.read_pin(audit_pin)
    p.require(a['units'] == 16 and a['episodes'] == 384 and a['binding_sha256'] == expected
              and a['seal_sha256'] == seal_sha and a['formal_payload_reads'] == 0
              and a['native_constructs'] == a['native_steps'] == a['updates'] == 0, 'independent CPU audit output')
    return dict(seal=entry.pin(seal), audit=audit_pin, audit_process=launch, gate=a['gate'],
                formal_execution_authorized=False)


def run_attempt(key, expected, data, snapshot):
    attempt = next_dir(LOG / 'attempts')
    number = attempt.name
    record = dict(attempt=number, key=key, binding_sha256=expected, boot_id=boot_id(),
                  supervisor_pid=os.getpid(), gpu=snapshot, utc=entry.utc(),
                  shared_gpu_coexistence=True, user_gpu_authorization=data['hardware']['authorization'],
                  no_automatic_retry=True)
    launch_sha = commit(attempt / 'launch.json', record)
    root, arm = key.split('/')
    try:
        receipt = entry.launch([sys.executable, '-m', MODULE, 'primary', expected, root, arm],
            console=attempt / 'primary.log', seconds=data['max_unit_wall_seconds'],
            rss_limit=data['rss_limit_bytes'], environment=dict(
                entry.scoped_env(True), CRAFT_V2_LAUNCH_SHA=launch_sha, CRAFT_DEV2_RECOVERY_ATTEMPT=number))
        commit(attempt / 'worker-exit.json', receipt)
    finally:
        commit(attempt / 'gpu-end.json', entry.dev.gpu_snapshot())


def execute(expected):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'hide CUDA in the recovery supervisor')
    data, index = load(expected)
    for path in (OUT, LOG, WEIGHTS):
        mkdir(path)
    with (LOG / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        target = LOG / 'completion.json'
        if target.exists():
            completed = read(target)
            p.require(p.read_pin(completed['seal']) == inventory(index, expected, can_archive=False)
                      and p.read_pin(completed['audit'])['seal_sha256'] == completed['seal']['sha256'],
                      'completed recovery evidence drift')
            print(json.dumps(dict(status='already_complete', completion=entry.pin(target))), flush=True)
            return
        while True:
            state = inventory(index, expected, can_archive=True)
            if not state['cost']['within_cap']:
                p.require(False, f'development budget cannot cover remaining units: {state["cost"]}')
            if len(state['units']) == len(ORDER):
                completion = finish(expected, data, state)
                commit(target, completion)
                print(json.dumps(dict(status='complete_independent_audit', completion=entry.pin(target))), flush=True)
                return
            gpu = entry.dev.gpu_snapshot()
            if not entry.dev.gpu_admitted(gpu):
                print(json.dumps(dict(status='gpu_gate_closed', gpu=gpu, completed_units=len(state['units']))),
                      flush=True)
                return
            key = ORDER[len(state['units'])]
            print(json.dumps(dict(status='starting_unit', key=key, completed_units=len(state['units']))), flush=True)
            run_attempt(key, expected, data, gpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode, parameters in (('execute', ()), ('preflight', ()), ('primary', ('root', 'arm')),
                             ('qualify', ('job', 'job_sha')), ('audit', ('seal_sha',))):
        command = sub.add_parser(mode)
        command.add_argument('sha')
        for name in parameters:
            command.add_argument(name)
    args = vars(parser.parse_args())
    mode, expected = args.pop('mode'), args.pop('sha')
    if mode == 'execute':
        execute(expected)
    elif mode == 'preflight':
        _, index = load(expected)
        before = retained(index)
        cost = total([u['counts'] for u in before.values()], [original_cost(index)], 7)
        p.require(cost['within_cap'], 'initial budget')
        print(json.dumps(dict(status='cpu_signing_preflight_passed', retained=list(before), pending=list(ORDER[9:]),
                             cost=cost, native_steps=0, parameter_updates=0, formal_payload_reads=0)))
    elif mode == 'audit':
        audit_worker(expected, args['seal_sha'])
    else:
        child(mode, expected, list(args.values()))


if __name__ == '__main__':
    main()
