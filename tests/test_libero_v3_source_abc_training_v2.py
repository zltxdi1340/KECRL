"""Full invented Step3 training/audit; no real payload, env or GPU work."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from experiments import libero_v3_source_abc_training_v2 as e
from experiments import run_libero_v3_source_abc_train_v2 as run
from experiments import audit_libero_v3_source_abc_train_v2 as audit

sys.path.insert(0, str(e.ROOT / 'tests'))
import test_libero_v3_source_abc_execution as human


def worker(root, mode):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cfg = json.loads((root / 'config.json').read_text()); inputs = json.loads((root / 'inputs.json').read_text())
    with human.human_only(root) as denied:
        profile = human.human_profile(cfg); gate = e.PayloadGate()
        if mode == 'train':
            human.algo.validate_policy = human.tiny_validate
            ledger = e.BudgetLedger(cfg, 'train')
            with gate.installed():
                e.checked_pin(gate, ledger, 'public_sha', inputs['public_weights'])
                with gate.operation(inputs['public_weights']['path'], 'load'):
                    public = ledger.call('public_load', torch.load, inputs['public_weights']['path'], weights_only=True)
                manifest = json.loads((root / 'manifest.json').read_text())
                def loader(*args, **kwargs):return run.FeatureCache(*args, **kwargs, manifest=manifest)
                result = run.train_core(cfg, inputs, profile, public, gate=gate, ledger=ledger, device=torch.device('cpu'), cache_factory=loader)
        else:
            from experiments.libero_action_component_audit_execution import zero_update_guard
            with gate.installed(), zero_update_guard():
                raw = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
                result = audit.audit_training(cfg, raw, profile, None, gate=gate, expected_inputs=inputs)
            e.write_new(root / 'audit.json', dict(**result, pid=os.getpid(), research_payload_reads=0))
        assert not denied
        print(json.dumps(dict(status=result['status'], pid=os.getpid(), mode=mode)), flush=True)


@pytest.fixture(scope='module')
def complete(tmp_path_factory):
    root = Path(os.environ['KECRL_ABC_V2_HUMAN_ROOT']) if 'KECRL_ABC_V2_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('step3-parent') / 'full'
    with human.human_only(root):
        human.setup_human(root)
        previous = json.loads((root / 'config.json').read_text()); cfg = e.make_config()
        for key in ['output', 'checkpoints', 'data_root']:cfg[key] = previous[key]
        for key in ['source_gradient_coordinates', 'source_inner_coordinate_writes', 'generator_gradient_coordinates',
            'generator_optimizer_coordinate_writes', 'target_adaptation_coordinate_writes']:
            cfg['budgets'][key] = previous['budgets'][key]
        (root / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    pids = []
    for mode in ['train', 'audit']:
        with (root / (mode + '.log')).open('x') as handle:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root), mode], cwd=e.ROOT,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(e.ROOT)}, stdout=handle, stderr=subprocess.STDOUT, timeout=300)
        assert result.returncode == 0, (root / (mode + '.log')).read_text()[-6000:]
        pids.append(json.loads((root / (mode + '.log')).read_text().splitlines()[-1])['pid'])
    assert len(set(pids)) == 2
    e.write_new(root / 'completion.json', dict(status='passed_invented_no_probe_query_training_and_audit',
        training=e.pin(root / 'output/train/training.json'), audit=e.pin(root / 'audit.json'), pids=pids,
        research_payload_reads=0, probe_query_reads=0, native_steps=0))
    return root


def test_complete600_9000_actual_calls_and_zero_probe_query(complete):
    proof = json.loads((complete / 'audit.json').read_text()); operations = proof['actual_operations']
    assert proof['status'] == e.AUDIT_STATUS
    assert operations['source_outer'] == 600 and operations['source_data_gradients'] == 4800
    assert operations['generator_vjp'] == 2400 and operations['source_inner'] == 1200
    assert operations['target_updates'] == operations['target_backward'] == 9000
    assert operations['query_forward'] == operations['initial_reads'] == operations['native_steps'] == 0
    assert operations['window_cache'] == 18 and operations['hdf5_opens'] == 36
    assert proof['probe_query_reads'] == 0
    raw = json.loads((complete / 'output/train/training.json').read_text())
    assert len(raw['targets']) == 18 and len(raw['sources']) == 12
    assert all('query' not in row for row in raw['targets'])


@pytest.mark.parametrize('probe', [0, 1])
def test_probe_query_remains_denied_even_after_all_training(probe):
    access = e.FoldAccess(probe, [])
    for seed in e.SEEDS:
        for arm in e.ARMS[1:]:access.source_complete(seed, arm, 50)
    access.admit(probe, 'meta_support')
    for seed in e.SEEDS:
        for arm in e.ARMS:access.target_complete(seed, arm, 500)
    with pytest.raises(ValueError):access.admit(probe, 'meta_query')


@pytest.mark.parametrize('probe', [0, 1])
def test_probe_support_denied_before_all_source_generators(probe):
    access = e.FoldAccess(probe, [])
    for seed in e.SEEDS:
        for arm in e.ARMS[1:]:
            if (seed, arm) != (e.SEEDS[-1], e.ARMS[-1]):access.source_complete(seed, arm, 50)
    with pytest.raises(ValueError):access.admit(probe, 'meta_support')
    access.source_complete(e.SEEDS[-1], e.ARMS[-1], 50)
    access.admit(probe, 'meta_support')


@pytest.mark.parametrize('task', [2, 6, 5, 8, 9])
def test_validation_heldout_remain_sealed(task):
    with pytest.raises(ValueError):e.FoldAccess(0, []).admit(task, 'meta_support')


def test_cache_rejects_probe_query_before_sha_or_open(monkeypatch):
    cache = object.__new__(run.FeatureCache); cache.probe = 0
    def fail(*a, **k):pytest.fail('SHA/open cache parent reached')
    monkeypatch.setattr(run.previous.FeatureCache, 'build', fail)
    with pytest.raises(ValueError):cache.build(0, 'meta_query')


def test_revision_only_shrinks_data_and_keeps_training_settings():
    cfg = e.make_config(); old = json.loads(e.science.CONFIG.read_text())
    for key in ['policy', 'architecture', 'context', 'seeds', 'folds', 'source_optimizer', 'adaptation', 'sampling', 'runtime', 'continuation']:
        assert cfg[key] == old[key]
    caps = e.caps(cfg, 'train'); parent_caps = e.base.caps(old, 'train')
    assert set(caps) == set(parent_caps)
    assert all(v <= parent_caps[k] for k, v in caps.items())
    assert caps['query_forward'] == 0


@pytest.mark.parametrize('field', ['query_forward', 'source_outer', 'generator_vjp', 'target_updates'])
def test_tampered_operation_counts_rejected(field, complete):
    cfg = json.loads((complete / 'config.json').read_text()); raw = json.loads((complete / 'output/train/training.json').read_text())
    raw['ledger']['counts'][field]['completed'] += 1
    with human.human_only(complete), e.PayloadGate().installed() as gate, pytest.raises(ValueError):
        audit.audit_training(cfg, raw, human.human_profile(cfg), None, gate=gate,
            expected_inputs=json.loads((complete / 'inputs.json').read_text()))


@pytest.mark.parametrize('condition', ['query_result', 'query_allowed', 'probe_cache', 'barrier', 'task_trace'])
def test_tampered_probe_isolation_rejected(condition, complete):
    cfg = json.loads((complete / 'config.json').read_text()); raw = json.loads((complete / 'output/train/training.json').read_text())
    if condition == 'query_result':raw['targets'][0]['query'] = dict(loss=0.)
    elif condition == 'query_allowed':raw['probe_query_allowed'] = True
    elif condition == 'probe_cache':raw['folds'][0]['caches'][-1]['role'] = 'meta_query'
    elif condition == 'barrier':raw['events'][0]['task'] = 0
    else:raw['autograd_trace'][0]['task'] = 0
    with human.human_only(complete), e.PayloadGate().installed() as gate, pytest.raises(ValueError):
        audit.audit_training(cfg, raw, human.human_profile(cfg), None, gate=gate,
            expected_inputs=json.loads((complete / 'inputs.json').read_text()))


def test_eval_binding_refused_until_real_training_audited():
    with pytest.raises(FileNotFoundError):e.training_receipt(e.make_config())
    assert not e.binding_path('eval').exists()


if __name__ == '__main__':worker(Path(sys.argv[1]), sys.argv[2])
