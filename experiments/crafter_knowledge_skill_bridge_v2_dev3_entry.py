"""Version-bound development-v3 supervisor and independent CPU readback."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import fcntl
import os
import sys
import tempfile
from xml.etree import ElementTree

from experiments import crafter_knowledge_skill_bridge_v2_dev3_budget as meter
from experiments import crafter_knowledge_skill_bridge_v2_dev3_kernel as kernel
from experiments import crafter_knowledge_skill_bridge_v2_dev3_synthetic as synthetic
from experiments.crafter_knowledge_skill_bridge_v2_dev2_initial_rgb import fingerprints

p, e, dev2, files = kernel.p, kernel.e, kernel.dev2, meter.files
entry = dev2.entry
MODULE = f'experiments.{p.NAME}_dev3_entry'
BINDING = p.CONFIG / f'{p.NAME}_development_v3_execution_v1.json'
OUT, LOG, WEIGHTS = (p.ROOT / folder / p.SLUG / 'development-v3' for folder in ('results', 'logs', 'checkpoints'))
GRANT = dict(path=f'configs/{p.NAME}_development_v3_sandbox_execution_v1.json',
             sha256='fe5658eda3d9abfc1b2137b793fd7753f60d20621a14681d3ff1e1bd4b01201a')
REUSED_IDENTITY = dict(path=f'configs/{p.NAME}_development_execution_v3.json',
                       sha256='a8a6663cb25f548cda665875a656cc4aca8ea3c62c94f441ab420b7339a4ddf7')
SOURCES = dev2.SOURCE_PATHS | {f'experiments/{p.NAME}_dev3_{file}.py'
    for file in ('budget', 'kernel', 'synthetic', 'entry', 'handoff_v1', 'oscillation_v1', 'rate_v1', 'rate_v2')} | {
    f'experiments/{p.NAME}_dev2_recovery_v1.py', 'scripts/with_storage.sh', 'scripts/storage_env.sh',
    'experiments/__init__.py', 'src/__init__.py', 'src/skills/__init__.py'}


def binding(expected):
    p.require(sys.dont_write_bytecode and sys.flags.optimize == 0 and os.path.ismount('/data'),
              'persistent storage and active validators')
    data = p.read(BINDING, expected)
    grant = p.read_pin(GRANT)
    previous = p.read_pin(REUSED_IDENTITY)
    p.require(data['status'] == 'issued_development_v3_only' and data['authorization'] == GRANT
              and data['approved_development_identity'] == REUSED_IDENTITY and data['formal_payload_access'] is False
              and data['assets'] == previous['assets'] and data['native_files'] == previous['native_files']
              and data['runtime'] == previous['runtime'] and data['hardware'] == grant['hardware']
              and data['manifest'] == previous['manifest'] and data['public_first_frames'] == previous['development_initial_rgb']
              and data['entrypoint'] == MODULE and data['unit_order'] == list(meter.ORDER)
              and data['role_caps'] == {arm: {role: list(cap) for role, cap in meter.role_caps(arm).items()}
                                       for arm in p.ARMS}
              and data['unit_caps'] == {key: meter.unit_caps(key) for key in meter.ORDER}
              and data['cumulative_caps'] == meter.CAPS == grant['budget']['cumulative_caps']
              and data['gate'] == grant['development_gate'], 'development-v3 authorized binding and budget')
    p.require(data['kernel'] == dict(features=kernel.FEATURES, adapt_lr=kernel.ADAPT_LR,
              prior_lr=kernel.PRIOR_LR, transfer_lr=kernel.TRANSFER_LR, reserve_minimum=1), 'fixed dev3 adaptation')
    executable = data['runtime']['executable']
    p.require(str(sys.executable) == executable['path']
              and p.digest(Path(sys.executable).read_bytes()) == executable['sha256'], 'fixed Python interpreter')
    p.require(len(data['sources']) == len(SOURCES) and {ref['path'] for ref in data['sources']} == SOURCES
              and all(entry.pin(p.ROOT / ref['path']) == ref for ref in data['sources']), 'fixed reviewed source closure')
    p.require(data['max_unit_wall_seconds'] == previous['max_unit_wall_seconds']
              and data['max_audit_wall_seconds'] == previous['max_audit_wall_seconds']
              and data['rss_limit_bytes'] == previous['rss_limit_bytes'], 'fixed watchdog limits')
    p.require(entry.pin(p.ROOT / grant['governance']['path']) == grant['governance'], 'authorization document drift')
    receipt = data['regression']
    regression_path = cpu_evidence(receipt)
    p.require(entry.pin(regression_path) == receipt, 'regression receipt drift')
    suites = list(ElementTree.parse(regression_path).iter('testsuite'))
    p.require(suites and sum(int(suite.attrib['tests']) - int(suite.attrib['skipped']) for suite in suites) > 0
              and all(int(suite.attrib[k]) == 0 for suite in suites for k in ('errors', 'failures')),
              'passing CPU regression receipt')
    acceptance_ref = data['synthetic_acceptance']
    acceptance_path = cpu_evidence(acceptance_ref, 'completion.json')
    acceptance = p.read_pin(acceptance_ref)
    p.require(acceptance['passed'] is True and acceptance['units'] == 16 and acceptance['episodes'] == 384
              and acceptance['native_constructs'] == acceptance['native_steps'] == acceptance['native_updates'] == 0,
              'dev3 empirical synthetic gate required before native execution')
    audit = cpu_evidence(acceptance['audit'], 'independent-audit.json')
    p.require(audit.parent == acceptance_path.parent, 'audit of the same synthetic matrix required')
    verification = p.read_pin(acceptance['audit'])
    p.require(verification['gate']['passed'] is True and verification['synthetic'] is True
              and verification['gate']['independently_audited'] is True
              and verification.get('handoff_profile') is None, 'passing independent synthetic audit for this kernel')
    candidate = cpu_evidence(data['synthetic_candidate'], 'candidate.json')
    p.require(candidate.parent == audit.parent and p.read_pin(data['synthetic_candidate'])['source']
              == entry.pin(Path(kernel.__file__)), 'synthetic candidate must match the bound kernel')
    manifest = p.read_pin(data['manifest'])
    rows = kernel.audit.validate_manifest(manifest)
    observed = p.read_pin(data['public_first_frames'])
    p.require(observed['manifest_sha256'] == data['manifest']['sha256']
              and set(observed['initial_rgb_sha256']) == {row['scene_id'] for row in rows}, 'approved development first frames')
    return data, manifest, rows


def cpu_evidence(ref, name=None):
    path = p.ROOT / ref['path']
    p.require(path.resolve() == path and path.parent.parent == synthetic.ROOT.parent
              and path.parent.name.startswith('development-v3-cpu-')
              and (name is None or name == path.name), 'development-v3 CPU evidence scope')
    return path


def read_pins(data):
    return (p.ROOT / ref['path'] for ref in (GRANT, REUSED_IDENTITY, data['public_first_frames']))


def checked_first(data, rows):
    observed = p.read_pin(data['public_first_frames'])['initial_rgb_sha256']
    p.require(observed == fingerprints(rows, data['assets']), 'development-only first-frame prediction drift')
    return observed


def attempts(record, branch='attempts'):
    return tuple(base / branch / record['attempt'] / record['key'] for base in (OUT, WEIGHTS))


@contextmanager
def attempt_lock(folder, *, shared):
    with (folder / 'worker.lock').open('a') as lock:
        fcntl.flock(lock, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        yield


def archive(record):
    for active, sealed in zip(attempts(record), attempts(record, 'interrupted'), strict=True):
        p.require(active.resolve() == active and sealed.resolve() == sealed, 'attempt path symlink')
        if active.exists():
            p.require(not sealed.exists(), 'interrupted destination already exists')
            files.mkdir(sealed.parent)
            active.rename(sealed)
            files.sync_dir(sealed.parent)
            files.sync_dir(active.parent)


def stocktake(expected, *, recover):
    completed, history, losses = {}, [], []
    for path in sorted((LOG / 'attempts').glob('*/launch.json')):
        record = files.read(path)
        key = record['key']
        next_key = next((item for item in meter.ORDER if item not in completed), None)
        before = meter.accounting({k: value['counts'] for k, value in completed.items()}, losses)
        p.require(key == next_key and record['attempt'] == path.parent.name
                  and record['attempt'] == f"{len(history) + 1:06d}" and record['binding_sha256'] == expected
                  and record['reservation'] == meter.unit_caps(key) and entry.dev.gpu_admitted(record['gpu'])
                  and before['within_cap'] and record['global_reservation'] == before['reserved_with_remaining'],
                  'development-v3 attempt order or admission drift')
        launch = entry.pin(path)
        unit, weights = attempts(record)
        loss_file = path.parent / 'interruption.json'
        if (unit / 'receipt.json').is_file():
            p.require(not loss_file.exists(), 'interrupted/complete overlap')
            _, receipt = files.checked_unit(unit, weights, key, launch, expected)
            meter.validate(key, receipt['counts'])
            completed[key] = receipt
        else:
            archived, _ = attempts(record, 'interrupted')
            if not loss_file.exists():
                p.require(recover, 'audit cannot archive incomplete attempts')
                with attempt_lock(path.parent, shared=False):
                    p.require(not (unit / 'receipt.json').exists(), 'worker finished during recovery; restart supervisor')
                    archive(record)
                    files.commit(loss_file, dict(key=key, **meter.interruption(archived, key)))
            loss = files.read(loss_file)
            p.require(not any(folder.exists() for folder in attempts(record))
                      and loss == dict(key=key, **meter.interruption(archived, key)), 'interrupted ledger changed')
            losses.append((key, loss))
        end = path.parent / 'gpu-end.json'
        if end.exists():
            snapshot = files.read(end)
            p.require(snapshot['index'] == 0 and snapshot['uuid'] == p.UUID, 'terminal physical GPU0')
        history.append(dict(key=key, launch=launch, gpu_end=entry.pin(end) if end.exists() else None,
                            interruption=entry.pin(loss_file) if loss_file.exists() else None))
    return dict(binding_sha256=expected, units=list(completed.values()), attempts=history,
                cost=meter.accounting({k: value['counts'] for k, value in completed.items()}, losses))


@contextmanager
def worker_scope(data, first, log_dir, out, weights, arm, slot):
    original_boundary = entry.install_boundary

    def boundary(document, *, writing=(), reading=()):
        for folder in writing:
            for path in (folder, *folder.parents):
                if path in (OUT, LOG, WEIGHTS, p.ROOT):
                    break
                files.sync_dir(path)
        original_boundary(document, writing=writing, reading=(*reading, *read_pins(data)))
        if writing:
            scratch = writing[0] / 'worker-scratch'
            scratch.mkdir(exist_ok=True)
            os.environ.update(TMPDIR=str(scratch), TORCHINDUCTOR_CACHE_DIR=str(scratch), TRITON_CACHE_DIR=str(scratch))
            tempfile.tempdir = str(scratch)

    def durable(path, value):
        root = str(value.get('root', ''))
        if path == out / root / arm / 'receipt.json':
            files.sync_dir(weights / root / arm)
        return files.commit(path, value)

    changes = dict(MODULE=MODULE, BINDING=BINDING, binding=binding, LOG=log_dir, OUT=out, WEIGHTS=weights,
                   install_boundary=boundary, atomic=durable, append_file=files.journal)
    with kernel.scope(first), dev2.override(e, {'Budget': meter.metering(arm, slot)}), \
         dev2.override(p, {'MANIFEST': p.ROOT / data['manifest']['path']}), dev2.override(entry, changes), \
         dev2.override(entry.dev, {'unit': dev2.dev.unit, 'qualification': dev2.dev.qualification}):
        yield


def worker(mode, expected, arguments):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == p.UUID, 'GPU0-only worker')
    data, _, rows = binding(expected)
    first = checked_first(data, rows)
    number = os.environ['CRAFT_DEV3_ATTEMPT']
    p.require(number.isdecimal() and number.isascii() and number == f'{int(number):06d}', 'attempt number')
    log_dir = LOG / 'attempts' / number
    record = p.read(log_dir / 'launch.json', os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(record['attempt'] == number and record['binding_sha256'] == expected
              and record['boot_id'] == files.boot_id() and record['key'] in meter.ORDER, 'current worker claim')
    root, arm = record['key'].split('/')
    out, weights = (base / 'attempts' / number for base in (OUT, WEIGHTS))
    with attempt_lock(log_dir, shared=True):
        p.require(not (log_dir / 'interruption.json').exists(), 'attempt is already archived')
        if mode == 'primary':
            p.require(arguments == [root, arm], 'root-arm claim mismatch')
            files.mkdir(out / root)
            files.mkdir(weights / root)
            with worker_scope(data, first, log_dir, out, weights, arm, None):
                entry.primary(expected, int(root), arm)
        else:
            job, digest = arguments
            job = Path(job)
            slot = job.parent.name.removeprefix('qualification-')
            p.require(slot in (*p.SLOTS, 'chain') and job == out / root / arm / f'qualification-{slot}' / 'job.json',
                      'independent qualifier path denied')
            with worker_scope(data, first, log_dir, out, weights, arm, slot):
                entry.qualify_worker(expected, job, digest)


def audit_worker(expected, seal_sha, number):
    device = synthetic.cpu()
    data, manifest, rows = binding(expected)
    sealed = p.read(OUT / 'seal.json', seal_sha)
    job = LOG / 'audits' / number
    claim = p.read(job / 'claim.json', os.environ['CRAFT_V2_LAUNCH_SHA'])
    p.require(claim == dict(pid=os.getppid(), binding=expected, seal=seal_sha) and len(sealed['units']) == 16,
              'audit requires a complete seal and independent process')
    p.require(sealed == stocktake(expected, recover=False), 'sealed audit and physical ledger drift')
    records, dirs = [], {}
    for ref in sealed['units']:
        records.append(p.read_pin(ref['receipt']))
        _, dirs[ref['key']] = attempts(p.read_pin(ref['launch']))
    first = checked_first(data, rows)
    allowed = (p.ROOT / data['manifest']['path'], *read_pins(data),
               *(path for folder in dirs.values() for path in folder.glob('*.pt')))
    # Audit can read only the frozen development weights and four knowledge projections.
    with dev2.override(entry, {'BINDING': BINDING}), dev2.override(p, {'MANIFEST': p.ROOT / data['manifest']['path']}):
        entry.install_boundary(data, writing=(job,), reading=allowed)
    with kernel.scope(first), dev2.override(e.public, {'Native': synthetic.deny_native}):
        report = kernel.assess(records, manifest, p.projections(),
                               lambda r, a, sha: files.weight_blob(dirs[f'{r}/{a}'], sha),
                               e.public.Ground(Path(data['assets'])), first)
    files.commit(job / 'independent-audit.json', dict(report, binding=expected, seal_sha256=seal_sha,
                 device=device, formal_payload_reads=0, cost=sealed['cost']))


def execute(expected):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'supervisor hides CUDA')
    data, _, rows = binding(expected)
    checked_first(data, rows)
    for path in (OUT, LOG, WEIGHTS):
        files.mkdir(path)
    with (LOG / 'supervisor.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            state = stocktake(expected, recover=True)
            p.require(state['cost']['within_cap'], 'remaining development-v3 unit reservations exceed cumulative budget')
            if len(state['units']) == len(meter.ORDER):
                finish(expected, data, state)
                return
            next_key = meter.ORDER[len(state['units'])]
            gpu = entry.dev.gpu_snapshot()
            p.require(entry.dev.gpu_admitted(gpu), f'physical GPU0 shared memory gate closed: {gpu}')
            launch_attempt(expected, data, next_key, gpu, state['cost'])


def launch_attempt(expected, data, key, gpu, costs):
    parent = LOG / 'attempts'
    completed_launches = list(parent.glob('*/launch.json'))
    folder = parent / f'{len(completed_launches) + 1:06d}'
    files.mkdir(folder)
    claim = files.commit(folder / 'launch.json', dict(attempt=folder.name, key=key, binding_sha256=expected,
                         boot_id=files.boot_id(), supervisor_pid=os.getpid(), gpu=gpu, utc=entry.utc(),
                         reservation=meter.unit_caps(key), global_reservation=costs['reserved_with_remaining'],
                         shared_gpu_coexistence=True, no_automatic_retry=True))
    print(f'Development-v3 {key} starts under reservation {folder.name}', flush=True)
    try:
        result = entry.launch([sys.executable, '-m', MODULE, 'primary', expected, *key.split('/')],
                 console=folder / 'primary.log', environment=dict(entry.scoped_env(True),
                 CRAFT_V2_LAUNCH_SHA=claim, CRAFT_DEV3_ATTEMPT=folder.name),
                 seconds=data['max_unit_wall_seconds'], rss_limit=data['rss_limit_bytes'])
        files.commit(folder / 'worker-exit.json', result)
    finally:
        files.commit(folder / 'gpu-end.json', entry.dev.gpu_snapshot())


def finish(expected, data, state):
    p.require(len(state['units']) == 16 and state['cost']['within_cap'], 'full matrix required before audit')
    seal = OUT / 'seal.json'
    if seal.exists():
        p.require(files.read(seal) == state, 'immutable full seal drift')
    else:
        files.commit(seal, state)
    seal_pin = entry.pin(seal)
    target = LOG / 'completion.json'
    if target.exists():
        report = files.read(target)
        p.require(report['seal'] == seal_pin and p.read_pin(report['audit'])['seal_sha256'] == seal_pin['sha256'],
                  'sealed completion audit drift')
        return
    job = files.next_dir(LOG / 'audits')
    claim = files.commit(job / 'claim.json', dict(pid=os.getpid(), binding=expected, seal=seal_pin['sha256']))
    execution = entry.launch([sys.executable, '-m', MODULE, 'audit', expected, seal_pin['sha256'], job.name],
        console=job / 'audit-worker.log', environment=dict(entry.scoped_env(False), CRAFT_V2_LAUNCH_SHA=claim),
        seconds=data['max_audit_wall_seconds'], rss_limit=data['rss_limit_bytes'])
    audit_pin = entry.pin(job / 'independent-audit.json')
    report = p.read_pin(audit_pin)
    p.require(report['units'] == 16 and report['episodes'] == 384 and report['binding'] == expected
              and report['seal_sha256'] == seal_pin['sha256'] and report['formal_payload_reads'] == 0
              and report['native_constructs'] == report['native_steps'] == report['updates'] == 0,
              'independent CPU acceptance receipt')
    files.commit(target, dict(seal=seal_pin, audit=audit_pin, gate=report['gate'], audit_process=execution,
                             cost=state['cost'], formal_execution_authorized=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('execute', 'primary', 'qualify', 'audit'))
    parser.add_argument('sha')
    parser.add_argument('arguments', nargs='*')
    args = parser.parse_args()
    if args.mode == 'execute':
        p.require(not args.arguments, 'execute takes only the bound SHA')
        execute(args.sha)
    elif args.mode == 'audit':
        audit_worker(args.sha, *args.arguments)
    else:
        worker(args.mode, args.sha, args.arguments)
