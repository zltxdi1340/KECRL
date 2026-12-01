"""Prepare source-stage bindings; launch a real stage only by explicit command."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from experiments import libero_v3_source_abc_execution as e

TEST = 'tests/test_libero_v3_source_abc_execution.py'
DOC = 'docs/libero-v3-source-abc-execution-contract-2026-11-23.md'


def prepare(stage, validation):
    cfg, freeze = e.science.validate_freeze()
    output = Path(cfg['output'])
    proof = None
    if stage == 'eval':
        # Missing training completion must fail before writing an authorization.
        base = output / 'train'; proof = e.pin(base / 'completion.json')
        receipt = json.loads((base / 'completion.json').read_text())
        e.require(receipt == dict(status='complete_independently_audited_v3_ABC_training',
            training=e.pin(base / 'training.json'), audit=e.pin(base / 'independent-audit.json')), 'audited actual training required')
        audit = json.loads((base / 'independent-audit.json').read_text())
        e.require(audit['status'] == 'passed_independent_v3_ABC_training_audit' and audit['binding'] == e.pin(e.binding_path('train')),
            'actual source train audit required')
    binding = e.binding_path(stage)
    if binding.exists():
        e.preflight(e.science.CONFIG, binding, stage); return binding
    e.require(not (output / stage).exists(), 'fresh stage required; no automatic retry')
    e.require(not (output / (stage + '-started.json')).exists(), 'stage already claimed; versioned recovery required')
    e.require(bool(validation) and all(e.pin(r['path']) == r for r in validation), 'current synthetic/runtime evidence required')
    summary = next((r for r in validation if Path(r['path']).name == 'verification.json'), None)
    e.require(summary is not None, 'machine verification summary required')
    check = json.loads(Path(summary['path']).read_text())
    e.require(check['status'] == 'passed_zero_research_payload_execution_validation'
        and check['original_research_payload_reads'] == check['real_optimizer_updates'] == check['real_native_steps'] == 0
        and check['full_human_pipeline_passed'] is True and check['environment_check_passed'] is True,
        'complete human flow/environment check required before binding')
    body = e.contract(cfg)
    if e.CONTRACT.exists():e.require(json.loads(e.CONTRACT.read_text()) == body, 'execution contract differs')
    else:e.write_new(e.CONTRACT, body)
    auth = binding.with_name(binding.name.replace('-binding_', '-authorization_'))
    e.write_new(auth, e.authorization(cfg, stage))
    deps = {r['path']: r for r in freeze['dependencies']}
    for path in [e.ROOT / n for n in e.CODE + [TEST, DOC]] + [e.science.CONFIG, e.science.FREEZE, e.CONTRACT, auth]:
        item = e.pin(path)
        e.require(item['path'] not in deps or deps[item['path']] == item, 'immutable science dependency conflict')
        deps[item['path']] = item
    value = dict(status='bound_before_v3_source_payload', stage=stage, science=e.pin(e.science.CONFIG),
        scientific_freeze=e.pin(e.science.FREEZE), contract=e.pin(e.CONTRACT), authorization=e.pin(auth),
        code_dependencies=[deps[k] for k in sorted(deps)], validation=validation,
        declared_payload_pins=e.declared_inputs(cfg), payload_SHA_or_reads_during_binding=0,
        real_optimizer_updates_before_binding=0, real_native_steps_before_binding=0,
        prepared_at_UTC=datetime.now(timezone.utc).isoformat())
    if proof is not None:value['training_completion'] = proof
    e.write_new(binding, value); e.preflight(e.science.CONFIG, binding, stage)
    return binding


def process_rss(pid):
    """Sum process-tree RSS without executing/importing an environment in parent."""
    table = {}
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            text = path.read_text(); fields = text[text.rindex(')') + 2:].split()
            table[int(path.parent.name)] = (int(fields[1]), int(fields[21]) * os.sysconf('SC_PAGE_SIZE'))
        except (OSError, ValueError, IndexError):continue
    chosen = {pid}
    while True:
        new = chosen | {p for p, (parent, _) in table.items() if parent in chosen}
        if new == chosen:break
        chosen = new
    return sum(table[p][1] for p in chosen if p in table)


def launch(command, *, console, environment, seconds, rss_limit):
    start = time.monotonic(); process = None; peak = 0
    with Path(console).open('x') as handle:
        process = subprocess.Popen(command, cwd=e.ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                peak = max(peak, process_rss(process.pid))
                e.require(peak <= rss_limit, 'process-tree RSS cap')
                e.require(time.monotonic() - start <= seconds, 'stage watchdog wall cap')
                time.sleep(.25)
            e.require(process.returncode == 0, 'stage failed; inspect ' + str(console))
        except BaseException:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:os.killpg(process.pid, signal.SIGKILL); process.wait()
            raise
    return dict(command=command, pid=process.pid, exit_code=process.returncode, seconds=time.monotonic()-start,
        peak_process_tree_RSS_bytes=peak, console=e.pin(console))


def execute(stage, log, validation):
    binding = prepare(stage, validation)
    cfg, _ = e.preflight(e.science.CONFIG, binding, stage)
    log = Path(log); log.mkdir(parents=True, exist_ok=False)
    environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': '0', 'MUJOCO_EGL_DEVICE_ID': '0', 'MUJOCO_GL': 'egl',
        'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
        'OPENBLAS_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
    records = []
    try:
        for module, audit in [('run_libero_v3_source_abc', False), ('audit_libero_v3_source_abc', True)]:
            env = {**environment, 'CUDA_VISIBLE_DEVICES': ''} if audit else environment
            seconds = 1800 if audit else cfg['runtime']['training_and_cache_wall_seconds_max' if stage == 'train' else 'closed_loop_wall_seconds_max']
            records.append(launch([sys.executable, '-m', 'experiments.' + module, '--stage', stage],
                console=log / ('audit.log' if audit else 'primary.log'), environment=env, seconds=seconds,
                rss_limit=cfg['runtime']['RSS_limit_bytes']))
        result = dict(status='complete_stage_independently_audited', stage=stage, processes=records,
            completion=e.pin(Path(cfg['output']) / stage / 'completion.json'), validation_unlocked=False, heldout_unlocked=False)
        e.write_new(log / 'pipeline.json', result); return result
    except BaseException as error:
        e.write_new(log / 'stopped.json', dict(status='stopped_no_retry', stage=stage, error=repr(error), processes=records)); raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['train', 'eval'], default='train')
    parser.add_argument('--validation', type=Path, required=True, help='JSON list of current validation file paths')
    parser.add_argument('--prepare-binding', action='store_true')
    parser.add_argument('--run-stage', action='store_true')
    parser.add_argument('--log', type=Path)
    args = parser.parse_args()
    e.require(args.prepare_binding != args.run_stage, 'choose preparation or explicit real execution')
    validation = [e.pin(path) for path in json.loads(args.validation.read_text())]
    if args.prepare_binding:print(json.dumps(dict(status='binding_prepared_no_payload_access', binding=e.pin(prepare(args.stage, validation)))))
    else:
        e.require(args.log is not None, 'new persistent log directory required')
        print(json.dumps(execute(args.stage, args.log, validation)))
