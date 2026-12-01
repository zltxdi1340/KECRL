"""Restart path/authority checks, immutable human artifacts, zero research IO."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import sys

import pytest
import torch

from experiments import libero_v3_outer200_execution_v3 as e
from experiments import run_libero_v3_outer200_v3 as run
from experiments import audit_libero_v3_outer200_v3 as audit
from experiments import execute_libero_v3_outer200_v3 as execute
from experiments.libero_process_watchdog_v2 import launch


def config():
    return e.effective_config(e.science.make_science())


def test_storage_override_leaves_every_research_setting_unchanged():
    original = e.science.make_science()
    before = deepcopy(original)
    cfg = e.effective_config(original)
    assert original == before
    assert cfg['output'] == str(e.OUTPUT) and cfg['checkpoints'] == str(e.CHECKPOINTS)
    for key in set(cfg) - {'output', 'checkpoints'}:
        assert cfg[key] == original[key]
    assert cfg['seeds'] == [2026112701,2026112702,2026112703]
    assert e.caps(cfg) == e.parent.caps(original)


def test_complete_training_and_audit_modules_only_change_versioned_imports():
    assert len(e.core_equivalence()) == 2
    assert e.ComputeMonitor is e.parent.ComputeMonitor
    assert e.PayloadGate is e.parent.PayloadGate
    assert execute.launch is launch


@pytest.mark.parametrize('mode', [False, True])
@pytest.mark.parametrize('kind', ['source', 'target'])
def test_original_checkpoint_paths_cannot_be_opened_or_hashed(mode, kind):
    original = e.science.make_science()
    cfg = e.effective_config(original)
    gate = e.PayloadGate(cfg, e.declared_inputs(cfg), audit=mode)
    arm = e.ARMS[1] if kind == 'source' else e.ARMS[0]
    steps = 200 if kind == 'source' else 500
    path = Path(original['checkpoints']) / f'{kind}-0-{e.SEEDS[0]}-{arm}-last{steps}.pt'
    for operation in ['hash', 'load', 'write']:
        with pytest.raises(ValueError), gate.operation(path, operation):
            pytest.fail('old checkpoint IO must be rejected first')


@pytest.mark.parametrize('mode', [False, True])
def test_only_exact_thirty_new_checkpoint_slots_exist(mode):
    cfg = config()
    gate = e.PayloadGate(cfg, e.declared_inputs(cfg), audit=mode)
    paths = e.parent.checkpoint_paths(cfg)
    assert len(set(paths)) == 30
    assert all(p.parent == e.CHECKPOINTS for p in paths)
    assert sum(p.name.startswith('source-') for p in paths) == 12
    assert sum(p.name.startswith('target-') for p in paths) == 18
    for p in paths:
        assert gate.allowed[str(p.resolve())] == ({'hash', 'load'} if mode else {'hash', 'write'})


@pytest.mark.parametrize('task,role', [(0,'meta_query'), (2,'meta_support'), (6,'meta_query'),
    (5,'meta_support'), (8,'meta_support'), (9,'meta_query'), (0,'source_initial_0_19')])
def test_probe_query_and_later_partitions_still_rejected(task, role):
    access = e.FoldAccess(0, [])
    with pytest.raises(PermissionError):
        access.admit(task, role)


def test_probe_support_before_source_completion_is_rejected():
    with pytest.raises(PermissionError):
        e.FoldAccess(0, []).admit(0, 'meta_support')


@pytest.mark.parametrize('kind,limit', [('source_outer',2400), ('source_data_gradients',19200),
    ('identity_pullbacks',9600), ('source_inner',4800), ('target_updates',9000)])
def test_restart_budget_does_not_borrow_or_silently_expand(kind, limit):
    ledger = e.BudgetLedger(config())
    ledger.begin(kind, limit)
    ledger.finish(kind, limit)
    with pytest.raises(RuntimeError, match='frozen operation cap exceeded'):
        ledger.begin(kind)


@pytest.mark.parametrize('path', [e.parent.BINDING, e.ROOT/'configs/wrong-binding.json'])
def test_other_binding_rejected_before_parent_validation(path, monkeypatch):
    monkeypatch.setattr(e.parent, 'preflight', lambda *_: pytest.fail('must reject path first'))
    with pytest.raises(ValueError):
        e.preflight(path)


@pytest.mark.parametrize('name', ['progress.json', 'binding-console.log', 'console.log'])
def test_dynamic_logs_refused_before_hashing(name, monkeypatch):
    monkeypatch.setattr(e, 'pin', lambda *_: pytest.fail('must refuse validation list before hashing'))
    paths = [e.LOG/n for n in sorted(e.VALIDATION_NAMES)]
    paths[0] = e.LOG/name
    with pytest.raises(ValueError):
        e.validation_pins(paths)


@pytest.mark.parametrize('failure_stage', [None, 'train', 'audit'])
def test_two_stage_launch_uses_new_modules_and_stops_without_retry(tmp_path, monkeypatch, failure_stage):
    cfg = config()
    cfg['output'] = str(tmp_path/'output')
    monkeypatch.setattr(e, 'preflight', lambda binding: (cfg, {}))
    monkeypatch.setattr(e, 'pin', lambda path: dict(path=str(path),sha256='0'*64))
    calls = []

    def start(command, **kw):
        stage = 'audit' if 'audit_' in command[2] else 'train'
        calls.append((stage, command, kw))
        if stage == failure_stage:
            raise RuntimeError('invented failure')
        return dict(pid=10+len(calls),exit_code=0)

    monkeypatch.setattr(execute, 'launch', start)
    if failure_stage:
        with pytest.raises(RuntimeError, match='invented failure'):
            execute.execute(e.BINDING, tmp_path/'log')
        stopped = json.loads((tmp_path/'log/stopped.json').read_text())
        assert stopped['status'] == 'stopped_no_retry'
        assert not (tmp_path/'log/pipeline.json').exists()
    else:
        result = execute.execute(e.BINDING, tmp_path/'log')
        assert result['physical_steps'] == 0
        assert result['validation_unlocked'] is result['heldout_unlocked'] is False
    assert [x[0] for x in calls] == (['train'] if failure_stage == 'train' else ['train','audit'])
    for stage, command, kw in calls:
        assert command[2] == f'experiments.{"audit" if stage=="audit" else "run"}_libero_v3_outer200_v3'
        assert kw['environment']['CUDA_VISIBLE_DEVICES'] == ('' if stage=='audit' else '0')
        assert kw['seconds'] == (1800 if stage=='audit' else 3600)
        assert kw['rss_limit'] == 8*1024**3


def fresh_synthetic_audit():
    """Recheck the old full human run with this version, never rerun training."""
    from test_libero_v3_outer200_execution_v2 import human_profile
    from test_libero_v3_source_abc_execution import human_only
    from experiments.libero_action_component_audit_execution import zero_update_guard
    e.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU-only fixture audit')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    root = e.parent.SYNTHETIC_ROOT
    cfg = json.loads((root/'config.json').read_text())
    inputs = json.loads((root/'inputs.json').read_text())
    primary = json.loads((root/'primary-process.json').read_text())
    raw = json.loads((root/'output/train/training.json').read_text())
    e.require(primary['pid'] != os.getpid(), 'fresh independent process required')
    e.require(primary['training_result'] == e.pin(root/'output/train/training.json'), 'human metadata changed')
    with human_only(root) as denied:
        gate = e.PayloadGate(cfg, inputs, audit=True)
        profile = human_profile(cfg)
        with gate.installed(), zero_update_guard():
            item = inputs['public_weights']
            with gate.operation(item['path'], 'hash'):
                e.require(e.pin(item['path']) == item, 'invented public SHA changed')
            with gate.operation(item['path'], 'load'):
                public = torch.load(item['path'], map_location='cpu', weights_only=True)
            report = audit.audit_training(cfg, raw, profile, public, gate=gate, expected_inputs=inputs)
        e.require(denied == gate.denials == [], 'synthetic audit attempted original payload access')
    rows = [dict(row, success=False) for row in e.science.episodes()]
    decision = e.science.decision(rows)
    e.require(not decision['passed'] and not decision['validation_authorized']
        and not decision['heldout_authorized'], 'no-gate must keep later partitions sealed')
    e.durable_json(e.LOG/'fresh-human-audit.json', dict(**report,
        pid=os.getpid(), primary_pid=primary['pid'], original_research_payload_reads=0,
        original_research_payload_SHA=0, new_training_updates=0, previous_human_primary=e.pin(root/'primary-process.json'),
        human_config=e.pin(root/'config.json'), human_training=e.pin(root/'output/train/training.json'),
        simulated_episode_count=len(rows), decision=decision, payload_events=gate.events))
    print(json.dumps(dict(status=report['status'],checks=report['checks'],primary_pid=primary['pid'],
        audit_pid=os.getpid(),new_training_updates=0)),flush=True)


if __name__ == '__main__':
    if sys.argv[1:] != ['--fresh-synthetic-audit']:
        raise SystemExit('test-only fixed invented artifact audit')
    fresh_synthetic_audit()
