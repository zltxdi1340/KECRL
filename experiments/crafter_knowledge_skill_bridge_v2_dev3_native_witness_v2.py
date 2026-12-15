"""Signed development-only native replay of witness-v2 configuration."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from xml.etree import ElementTree

from experiments import crafter_knowledge_skill_bridge_v2_dev3_entry as runner
from experiments import crafter_knowledge_skill_bridge_v2_dev3_witness_v2 as witness

p, kernel, files, meter = runner.p, runner.kernel, runner.files, runner.meter
MODULE = f'experiments.{p.NAME}_dev3_native_witness_v2'
BINDING = p.CONFIG / f'{p.NAME}_development_v3_native_witness_v2_execution_v1.json'
NAMESPACE = 'development-v3-native-witness-v2'
OUT, LOG, WEIGHTS = (p.ROOT / folder / p.SLUG / NAMESPACE for folder in ('results', 'logs', 'checkpoints'))
SOURCE = runner.SOURCES | {str(Path(__file__).resolve().relative_to(p.ROOT)),
                           f'experiments/{p.NAME}_dev3_witness_v1.py', f'experiments/{p.NAME}_dev3_witness_v2.py',
                           f'tests/test_{p.NAME}_dev3_native_witness_v2.py'}
CPU = witness.OUTPUT
REPORT = p.ROOT / 'docs' / f'{p.SLUG}-dev3-witness-budget-calibration-2026-12-10.md'
DECISION = p.ROOT / 'docs' / f'{p.SLUG}-dev3-native-witness-v2-execution-2026-12-10.md'
ADAPTER_REGRESSION = p.ROOT / 'logs' / p.SLUG / 'development-v3-cpu-native-witness-v2-preflight' / 'regression-v4.xml'
PINS = {
    'clock': (witness.CONFIG, '019715478644c7eeab2c0e79e64c56a6bf509059f257bc95977f1a73a8b0ebb8'),
    'candidate': (CPU / 'candidate.json', '66f414088a2d8bd4b0cb5be7cb3c66befc2d3f91357a817c26576344a974443b'),
    'seal': (CPU / 'units.json', '78c11216745099e7af7497a8e08c7018f3aaacc8586b7241fec0e9b151a739dd'),
    'audit': (CPU / 'independent-audit.json', 'e69ae139cc29f6b06dbe08d62c786fa6089221087841a71a79ba7e51a538869f'),
    'completion': (CPU / 'completion.json', 'f8f57f37c186bd142662ad598abf18f9b4ece836fa4b9f6bddf7590cef536d3f'),
    'reuse': (CPU / 'reuse-time-readback.json', '98d10f4c953950b7e90a90e2d888e442cb6637289027da19bed16ddab6b845b4'),
    'previous_regression': (CPU.with_name('development-v3-cpu-witness-regression-v2') / 'junit.xml',
                            'cc1781c74539ec5e214d11627c4ec9cfac57461b8f178deb91ed7302b9dfbe1c'),
}
FIT_PROFILE = 'detour-sequence'
BASE_SCOPE = runner.worker_scope
BASE_ASSESS = kernel.assess


def fixed_pins():
    return {name: {'path': str(path.relative_to(p.ROOT)), 'sha256': digest}
            for name, (path, digest) in PINS.items()}


def checked_regression(path):
    suites = list(ElementTree.parse(path).iter('testsuite'))
    p.require(suites and all(int(s.attrib[key]) == 0 for s in suites
                            for key in ('errors', 'failures', 'skipped')), 'CPU regression did not pass')
    return sum(int(s.attrib['tests']) for s in suites)


def evidence(*, full=False):
    refs = fixed_pins()
    checked = {name: p.read_pin(ref) for name, ref in refs.items() if name != 'previous_regression'}
    r = PINS['previous_regression'][0]
    p.require(files.entry.pin(r) == refs['previous_regression'] and checked_regression(r) == 55,
              'pinned 55 CPU regressions required')
    witness.check_config(checked['clock'])
    completion, audit, seal, candidate, reuse = (checked[key] for key in ('completion', 'audit', 'seal', 'candidate', 'reuse'))
    p.require(completion['audit'] == reuse['audit'] == refs['audit']
              and audit['seal'] == refs['seal'] and seal['inputs'] == candidate
              and candidate['config'] == refs['clock']
              and candidate['source'] == files.entry.pin(Path(witness.base.__file__))
              and candidate['versioned_source'] == files.entry.pin(Path(witness.__file__)),
              'witness-v2 evidence lineage')
    p.require(completion['passed'] is True and completion['units'] == 16 and completion['episodes'] == 384
              and completion['native_constructs'] == completion['native_steps'] == completion['updates'] == 0
              and audit['synthetic'] is True and audit['native_allowed'] is False
              and audit['original_qualification_replayed'] is True, 'synthetic witness gate evidence')
    gate = audit['gate']
    p.require(gate['passed'] is True and gate['independently_audited'] is True
              and gate['slot_qualification_passed'] is True
              and gate['totals'] == dict(zip(p.ARMS, (0, 52, 85, 94), strict=True))
              and gate['paired']['C_minus_B']['differences'] == [3, 8, 11, 11]
              and gate['paired']['D_minus_C']['differences'] == [6, 3, 0, 0],
              'witness-v2 audited development results changed')
    p.require(len(reuse['reuse']) == 4 and all(row['calls'] == row['success'] == 24 and row['updates'] == 0
                                             for row in reuse['reuse']), 'frozen reuse evidence')
    fit_audit = p.read_pin(candidate['baseline_audit'])
    p.require(fit_audit['handoff_profile'] == FIT_PROFILE and fit_audit['seal'] == candidate['baseline'],
              'detour training and independent readback lineage')
    fit_ref = witness.base.BASELINE / 'candidate.json'
    fit = files.read(fit_ref)
    rates = runner.synthetic.PROFILES[FIT_PROFILE]
    p.require(fit['handoff_profile'] == FIT_PROFILE and fit['encoder'] == runner.synthetic.handoff.LOCAL_FEATURES
              and tuple(fit[name] for name in ('adapt_lr', 'prior_lr', 'transfer_lr')) == rates
              and fit['manifest'] == candidate['manifest'] == runner.synthetic.MANIFEST
              and all(files.entry.pin(p.ROOT / ref['path']) == ref for ref in fit['sources']),
              'exact synthetic training profile')
    if full:
        names = [f'{root}-{arm}.json' for root in p.DEV_ROOTS for arm in p.ARMS]
        p.require([p.ROOT / ref['path'] for ref in seal['units']] == [CPU / name for name in names]
                  and all(files.entry.pin(p.ROOT / ref['path']) == ref for ref in seal['units']),
                  'all sixteen witness-v2 unit bytes')
    return refs, files.entry.pin(fit_ref), fit


def binding_content(*, full=False):
    refs, fit_pin, fit = evidence(full=full)
    previous = p.read_pin(runner.REUSED_IDENTITY)
    grant = p.read_pin(runner.GRANT)
    p.require(not grant['admission']['formal_execution_authorized']
              and files.entry.pin(p.ROOT / grant['governance']['path']) == grant['governance']
              and meter.CAPS == grant['budget']['cumulative_caps']
              and checked_regression(ADAPTER_REGRESSION) > 0, 'native development admission')
    return dict(schema=f'{p.NAME}_development_v3_native_witness_v2_execution_v1',
                status='issued_native_development_only', authorization=runner.GRANT,
                approved_development_identity=runner.REUSED_IDENTITY, entrypoint=MODULE,
                output_prefixes=[str(path.relative_to(p.ROOT)) for path in (OUT, LOG, WEIGHTS)],
                formal_execution_authorized=False, formal_payload_access=False,
                audit_formal_payload_reads=0, audit_formal_payload_hashes=0, formal_native_constructs=0,
                preserve_gpu1_for='RoboCasa365', budget_namespace='development-v3',
                manual_restart_same_binding=True, exclusive_supervisor_and_worker_locks=True,
                independent_cpu_audit_after_full_seal=True, development_outcome_is_not_formal=True,
                composition=dict(clock='witness_v2', paired=True, max_env_steps=24, max_request_steps=12,
                                 separate_task_time_ledger=True),
                train_profile=dict(name=FIT_PROFILE, features=fit['encoder'], adapt_lr=fit['adapt_lr'],
                                   prior_lr=fit['prior_lr'], transfer_lr=fit['transfer_lr'],
                                   synthetic_weight_imported=False, rerun_independent_qualification=True),
                cpu_evidence=refs, synthetic_training_candidate=fit_pin,
                calibration_report=files.entry.pin(REPORT), decision=files.entry.pin(DECISION),
                regression=files.entry.pin(ADAPTER_REGRESSION),
                hardware=grant['hardware'], gate=grant['development_gate'], unit_order=list(meter.ORDER),
                role_caps={arm: {role: list(cap) for role, cap in meter.role_caps(arm).items()} for arm in p.ARMS},
                unit_caps={key: meter.unit_caps(key) for key in meter.ORDER}, cumulative_caps=meter.CAPS,
                initial_reservation=meter.accounting({}, [])['reserved_with_remaining'],
                manifest=previous['manifest'], public_first_frames=previous['development_initial_rgb'],
                assets=previous['assets'], native_files=previous['native_files'], runtime=previous['runtime'],
                max_unit_wall_seconds=previous['max_unit_wall_seconds'],
                max_audit_wall_seconds=previous['max_audit_wall_seconds'],
                rss_limit_bytes=previous['rss_limit_bytes'],
                sources=[files.entry.pin(p.ROOT / name) for name in sorted(SOURCE)])


def binding(expected, *, full=False):
    p.require(sys.dont_write_bytecode and sys.flags.optimize == 0 and os.path.ismount('/data'),
              'persistent storage and active validators')
    data = p.read(BINDING, expected)
    p.require(data == binding_content(full=full), 'native witness-v2 binding drift')
    executable = data['runtime']['executable']
    p.require(str(sys.executable) == executable['path']
              and p.digest(Path(sys.executable).read_bytes()) == executable['sha256'], 'fixed Python interpreter')
    manifest = p.read_pin(data['manifest'])
    rows = kernel.audit.validate_manifest(manifest)
    p.require(len(rows) == 1888 and data['manifest'] == runner.synthetic.MANIFEST,
              'exact approved development roster')
    return data, manifest, rows


@contextmanager
def mechanics(first, *, support):
    with runner.synthetic.scope(first, FIT_PROFILE, support=support), \
         kernel.dev2.override(kernel.e, {'composition': witness.composition}):
        yield


@contextmanager
def worker_scope(data, first, log_dir, out, weights, arm, slot):
    with BASE_SCOPE(data, first, log_dir, out, weights, arm, slot), mechanics(first, support=slot is None):
        yield


def assess(units, manifest, views, load_weight, ground, first):
    with mechanics(first, support=False):
        report = BASE_ASSESS(units, manifest, views, load_weight, ground, first)
    # Independent replay has already reconstructed every task clock from public states.
    # Only physical events enter the environment budget; keep clock consumption separate.
    totals = {arm: {'task_time': 0, 'composition_steps': 0} for arm in p.ARMS}
    for unit in units:
        for row in unit['terminal']:
            total = totals[row['arm']]
            total['task_time'] += row['task_time']
            total['composition_steps'] += len(row['trace'])
    return dict(report, witness_clock='witness_v2', task_time_totals=totals,
                formal_payload_hashes=0, formal_execution_authorized=False,
                shared_gpu_coexistence=True, shared_gpu_wall_times_are_exclusive_benchmarks=False)


@contextmanager
def scope():
    with kernel.dev2.override(runner, dict(MODULE=MODULE, BINDING=BINDING, binding=binding, OUT=OUT,
            LOG=LOG, WEIGHTS=WEIGHTS, worker_scope=worker_scope)), kernel.dev2.override(kernel, {'assess': assess}):
        yield


def reject_competing_namespace():
    for folder in (LOG, OUT, WEIGHTS):
        other = [path for path in folder.parent.glob('development-v3*')
                 if path != folder and not path.name.startswith('development-v3-cpu-')]
        p.require(not other, 'other native development-v3 namespace requires cumulative-cost reconciliation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('preflight', 'execute', 'primary', 'qualify', 'audit'))
    parser.add_argument('sha')
    parser.add_argument('arguments', nargs='*')
    args = parser.parse_args()
    with scope():
        if args.mode in ('preflight', 'execute'):
            p.require(not args.arguments and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'hidden CUDA supervisor')
            reject_competing_namespace()
            if args.mode == 'execute':
                binding(args.sha, full=True)
                runner.execute(args.sha)
                return
            data, _, rows = binding(args.sha, full=True)
            runner.checked_first(data, rows)
            print(dict(status='cpu_preflight_passed', development_scenes=len(rows),
                       units=len(meter.ORDER), initial_reservation=data['initial_reservation']))
        elif args.mode == 'audit':
            runner.audit_worker(args.sha, *args.arguments)
        else:
            runner.worker(args.mode, args.sha, args.arguments)


if __name__ == '__main__':
    main()
