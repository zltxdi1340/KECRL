"""GPU0 routing and complete invented44 envelope; no research payload or GPU."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from experiments import libero_random_shift_gpu0_evaluation_v7 as p
from experiments import run_libero_random_shift_v7 as original
from experiments import audit_libero_random_shift_gpu0_v7 as audit
from experiments import execute_libero_random_shift_gpu0_v7 as driver
from test_libero_postgrasp_temporal_control import fixture as source_fixture
from test_libero_window_focus_execution_v6 import Adapter, entropy


@pytest.mark.parametrize('field', ['valid', 'physical_gpu', 'prefix_tolerance', 'RGB_tolerance', 'training_updates', 'GPU_UUID', 'runtime_environment', 'output'])
def test_device_manifest_allows_only_exact_revision(field, monkeypatch):
    cfg = dict(output='/invented/original', runtime_environment=dict(CUDA_VISIBLE_DEVICES='1', MUJOCO_EGL_DEVICE_ID='1', MUJOCO_GL='egl'),
        runtime_selection=dict(GPU_UUID='invented-gpu0'), numeric=dict(eval_device='GPU1'), policy=dict(unchanged=True))
    monkeypatch.setattr(p, 'pin', lambda path: dict(path=str(path), sha256='0' * 64))
    manifest = p.make_manifest(cfg)
    if field == 'valid':
        merged = p.merge_config(cfg, manifest)
        assert merged['policy'] == cfg['policy'] and cfg['numeric']['eval_device'] == 'GPU1'
        assert {k for k in cfg if cfg[k] != merged[k]} == {'output', 'runtime_environment', 'numeric'}
        assert merged['runtime_environment']['CUDA_VISIBLE_DEVICES'] == merged['runtime_environment']['MUJOCO_EGL_DEVICE_ID'] == '0'
    else:
        manifest[field] = 'invalid'
        with pytest.raises(ValueError, match='exact allowed changes'):
            p.merge_config(cfg, manifest)


def test_train_stage_and_full_gate_are_denied_before_work(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match='cannot train'):
        p.preflight(tmp_path / 'absent', tmp_path / 'absent', 'train')
    cfg = dict(output=str(tmp_path / 'new-output'))
    base = Path(cfg['output']) / 'handoff'
    base.mkdir(parents=True)
    p.write_new(base / 'completion.json', dict(status='complete_audited_postgrasp_handoff', decision=dict(passed=False)))
    monkeypatch.setattr(p, 'validate_config', lambda *_: (cfg, {}, {}))
    with pytest.raises(ValueError, match='has not admitted'):
        driver.prepare(tmp_path / 'config', 'full', [])
    assert not list(tmp_path.glob('**/*authorization*'))


def test_gpu_uuid_rejected_before_cuda_initialization(monkeypatch):
    from experiments import run_libero_random_shift_gpu0_v7 as runner
    from experiments import run_libero_source_internal_spt_spi_diagnostic_v2 as resource
    seen = []
    def idle(index):
        seen.append(index)
        return dict(target_gpu=['0', 'wrong-uuid'])
    monkeypatch.setattr(resource, 'idle_gpu', idle)
    with pytest.raises(ValueError, match='UUID'):
        runner.runtime(dict(GPU_UUID='required-uuid'))
    assert seen == [0]


def test_complete_invented_44_endpoints_gpu0_audit_and_full_refusal(tmp_path, monkeypatch):
    cfg = source_fixture(tmp_path)
    cfg['runtime_environment'] = dict(CUDA_VISIBLE_DEVICES='0', MUJOCO_EGL_DEVICE_ID='0', MUJOCO_GL='egl')
    cfg['windows'] = {a: 1 for a in p.ARMS}
    cfg['handoff_caps'] = p.parent.science.evaluation_caps(cfg, 'handoff')
    cfg['full_caps'] = p.parent.science.evaluation_caps(cfg, 'full')
    states = np.arange(19 * 92, dtype=np.float64).reshape(19, 92)
    jobs = p.parent.problems(cfg, 'handoff')
    adapters = []
    access = dict(numeric_rows_decoded=list(range(19)), global_to_local_index={str(i): i for i in range(19)},
        source_path=cfg['initial_bank']['path'], container_sha256='a' * 64, pickle_header_sha256='b' * 64,
        decoded_selected_bytes=19 * 92 * 8, skipped_rows_numerically_decoded=[], skipped_rows_buffered=False,
        used_pickle_or_torch_deserialization=False,
        selected_row_sha256={str(i): hashlib.sha256(states[i].tobytes()).hexdigest() for i in range(19)})
    training = dict(models=[dict(seed=s, controller=a, checkpoint=dict(weight_hash=f'{s}-{a}')) for s in p.SEEDS for a in p.ARMS])
    training_path = tmp_path / 'invented-training.json'
    p.write_new(training_path, training)

    def initial(ledger):
        ledger.begin('numeric_rows', 19)
        ledger.begin('initial_row_loads')
        ledger.finish('numeric_rows', 19)
        ledger.finish('initial_row_loads')
        return states, access

    def loader(seed, arm, ledger):
        ledger.call('checkpoint_sha', lambda: None)
        ledger.call('checkpoint_load', lambda: None)
        return ledger.call('model_create', lambda: dict(seed=seed, controller=arm))

    def adapter(_):
        obj = Adapter(jobs[len(adapters)])
        adapters.append(obj)
        return obj

    def predictor(model, observation, context, ledger):
        ledger.begin('temporal_rows')
        for _ in range(2):
            ledger.call('frozen_encoder', lambda x: None, np.zeros((1, 3, 128, 128), np.uint8))
            ledger.call('spatial_readout', lambda x: None, np.zeros((1, 512, 4, 4), np.float32))
        ledger.last_prediction_entropy = ledger.call('entropy_evaluation_summaries', lambda: entropy(1))
        ledger.finish('temporal_rows')
        return np.full(7, .1, np.float32), None

    def weights(model, seed, arm):
        return dict(seed=seed, controller=arm, weight_hash=f'{seed}-{arm}')

    result = original.evaluate_dataset(cfg, 'handoff', model_loader=loader, initial_loader=initial, adapter_factory=adapter,
        predictor=predictor, weight_checker=weights, source_loader=original.load_prefix, destination=Path(cfg['output']) / 'handoff')
    assert result['ledger']['counts']['native_steps']['completed'] == 15980 and len(result['episodes']) == 44
    assert all(a.closed for a in adapters) and result['ledger']['counts']['augmentation_rng_calls']['completed'] == 0
    config = tmp_path / 'invented-gpu0-manifest.json'
    binding = tmp_path / 'invented-gpu0-binding.json'
    p.write_new(config, dict(invented_only=True))
    p.write_new(binding, dict(invented_only=True))
    manifest = dict(GPU_UUID='invented-uuid', training=p.pin(training_path), original_science=p.pin(config), training_completion=p.pin(binding))
    gpu = dict(target_gpu=['0', 'invented-uuid', 'invented', '4', '0'], compute_processes_before_run='')
    base = Path(cfg['output']) / 'handoff'
    p.write_new(base / 'execution.json', dict(config=p.pin(config), binding=p.pin(binding), original_science=manifest['original_science'],
        training_completion=manifest['training_completion'], result=p.pin(base / 'result.json'), gpu=gpu,
        physical_gpu=0, GPU_UUID='invented-uuid', numerical=dict(float32=True, AMP=False, TF32=False, deterministic=True, cpu_threads=1, interop_threads=1)))
    monkeypatch.setattr(p, 'preflight', lambda *_: (cfg, manifest, {}))
    proof = audit.audit(config, binding, 'handoff')
    assert proof['episodes'] == 44 and not proof['decision']['passed'] and proof['new_native_steps'] == proof['policy_forwards'] == 0
    monkeypatch.setattr(p, 'validate_config', lambda *_: (cfg, manifest, {}))
    calls = []
    monkeypatch.setattr(driver, 'prepare', lambda *args: (calls.append(args[1]) or (cfg, manifest, binding)))
    monkeypatch.setattr(driver, 'launch', lambda *args, **kwargs: dict(invented_process=True))
    log = tmp_path / 'driver'
    log.mkdir()
    summary = driver.execute(config, log, [])
    assert calls == ['handoff'] and summary['full_episodes'] == 0 and summary['status'] == 'candidate_stopped_at_gpu0_handoff_gate'
    p.write_new(tmp_path / 'gpu0-human-completion.json', dict(status='invented_only_complete44_gpu0_audit_and_gate_rejection',
        episodes=44, maximum_native_steps=15980, independent_checks=proof['checks'], research_payload_reads=0, training_updates=0))
