"""Invented packets/window boundaries and complete44 revised-gate workflow only."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import pytest
from experiments import libero_random_shift_prefix_execution_v7r2 as p
from experiments import run_libero_random_shift_prefix_v7r2 as original
from experiments import audit_libero_random_shift_prefix_v7r2 as audit
from experiments import execute_libero_random_shift_prefix_v7r2 as driver
from experiments.libero_random_shift_prefix_gate_v7r2 import POLICY,compare
from test_libero_postgrasp_temporal_control import fixture as source_fixture
from test_libero_window_focus_execution_v6 import Adapter,entropy


def packet(step):
    return dict(agentview_rgb=np.zeros((128,128,3),np.uint8),eye_in_hand_rgb=np.zeros((128,128,3),np.uint8),
        joint_states=np.zeros(7,np.float32),gripper_states=np.zeros(2,np.float32),
        action=np.zeros(7,np.float32) if step else None,
        outcome=dict(reward=0.,terminated=False,truncated=False,success=False,terminal_reason=None) if step else None)


@pytest.mark.parametrize('step,pixels,delta,allowed',[(0,1,1,False),(64,1,1,True),(65,16,1,True),(65,17,1,False),
    (65,1,2,False),(66,1,1,False),(74,1,1,False),(75,1,1,False),(66,0,0,True)])
def test_reset_and_a_minus10_a_minus9_pixel_boundaries(step,pixels,delta,allowed):
    a=packet(step);b=deepcopy(a);b['eye_in_hand_rgb'].reshape(-1,3)[:pixels,0]=delta
    if allowed:
        record=compare(a,b,step=step,anchor=75)
        assert record['cameras']['eye_in_hand_rgb']['differing_pixels']==pixels
    else:
        with pytest.raises(ValueError,match='RGB'):compare(a,b,step=step,anchor=75)


@pytest.mark.parametrize('field',['joint_states','gripper_states','action','reward','terminated','signed_zero_state','signed_zero_reward'])
def test_public_quantities_always_bitwise_strict(field):
    a=packet(65);b=deepcopy(a)
    if field in ['joint_states','gripper_states','action']:b[field][0]=np.nextafter(np.float32(0),np.float32(1))
    elif field=='signed_zero_state':b['joint_states'][0]=-0.
    elif field=='signed_zero_reward':b['outcome']['reward']=-0.
    else:b['outcome'][field]=1 if field=='reward' else True
    with pytest.raises(ValueError):compare(a,b,step=65,anchor=75)


def test_two_camera_limits_independent_and_independent_formula_agrees():
    a=packet(65);b=deepcopy(a)
    for key in ['agentview_rgb','eye_in_hand_rgb']:b[key].reshape(-1,3)[:16,:]=1
    expected=compare(a,b,step=65,anchor=75)
    def arrays(v):
        return {**{k:np.stack([v[k]]*76) for k in p.SHAPES},'actions':np.zeros((75,7),np.float32),
            'rewards':np.zeros(75,np.float64),'terminated':np.zeros(75,bool),'truncated':np.zeros(75,bool)}
    actual=audit.independent_pair_record(arrays(a),arrays(b),65,75)
    assert actual==expected
    assert all(x['differing_pixels']==16 and x['differing_channels']==48 for x in actual['cameras'].values())
    reverse=compare(b,a,step=65,anchor=75)
    assert all(point[-1]==-1 for point in reverse['cameras']['agentview_rgb']['coordinates'])


def test_revision_rejects_training_and_full_without_gate(tmp_path,monkeypatch):
    with pytest.raises(ValueError,match='cannot train'):p.preflight(tmp_path/'absent',tmp_path/'absent','train')
    cfg=dict(output=str(tmp_path/'out'));folder=Path(cfg['output'])/'handoff';folder.mkdir(parents=True)
    p.write_new(folder/'completion.json',dict(status='complete_audited_postgrasp_handoff',decision=dict(passed=False)))
    monkeypatch.setattr(p,'validate_config',lambda *_:(cfg,{},{}))
    with pytest.raises(ValueError,match='has not admitted'):driver.prepare(tmp_path/'config','full',[])
    assert not list(tmp_path.glob('**/*authorization*'))


class ShiftAdapter(Adapter):
    def step(self,command):
        obs,reward,terminated,truncated,info=super().step(command)
        if self.job['controller']==p.ARMS[1] and self.t==self.job['anchor_step']-10:
            obs['eye_in_hand_rgb']=obs['eye_in_hand_rgb'].copy();obs['eye_in_hand_rgb'][8,9,1]^=np.uint8(1)
        return obs,reward,terminated,truncated,info


def test_invented_44_bounded_warnings_independent_audit_and_full_refusal(tmp_path, monkeypatch):
    cfg = source_fixture(tmp_path)
    cfg['runtime_environment'] = dict(CUDA_VISIBLE_DEVICES='0', MUJOCO_EGL_DEVICE_ID='0', MUJOCO_GL='egl')
    cfg['windows'] = {a: 1 for a in p.ARMS}
    cfg['handoff_caps'] = p.base.science.evaluation_caps(cfg, 'handoff')
    cfg['full_caps'] = p.base.science.evaluation_caps(cfg, 'full')
    cfg['prefix_gate']=deepcopy(POLICY)
    count=sum(s['anchor_step']+1 for s in cfg['handoff_sources'])
    for stage in ['handoff','full']:
        n=count if stage=='handoff' else 0
        cfg[stage+'_caps'].update(prefix_reference_frames=n,prefix_pair_comparisons=n,prefix_reference_bytes=n*(2*128*128*3+9*4))
    states = np.arange(19 * 92, dtype=np.float64).reshape(19, 92)
    jobs = p.problems(cfg, 'handoff')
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
        obj = ShiftAdapter(jobs[len(adapters)])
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
    assert len(result['render_warnings'])==22 and len(result['prefix_gate_checks'])==count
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
    assert proof['render_warning_frames']==22 and proof['prefix_pair_comparisons']==count
    assert proof['episodes'] == 44 and not proof['decision']['passed'] and proof['new_native_steps'] == proof['policy_forwards'] == 0
    monkeypatch.setattr(p, 'validate_config', lambda *_: (cfg, manifest, {}))
    calls = []
    monkeypatch.setattr(driver, 'prepare', lambda *args: (calls.append(args[1]) or (cfg, manifest, binding)))
    monkeypatch.setattr(driver, 'launch', lambda *args, **kwargs: dict(invented_process=True))
    log = tmp_path / 'driver'
    log.mkdir()
    summary = driver.execute(config, log, [])
    assert calls == ['handoff'] and summary['full_episodes'] == 0 and summary['status'] == 'candidate_stopped_at_gpu0_handoff_gate'
    p.write_new(tmp_path / 'prefix-human-completion.json', dict(status='invented_only_complete44_gpu0_audit_and_gate_rejection',
        episodes=44, maximum_native_steps=15980, warning_frames=22, prefix_comparisons=count, independent_checks=proof['checks'], research_payload_reads=0, training_updates=0))
    # An error in the first input frame must stop before candidate warm_forward.
    class ProtectedAdapter(Adapter):
        def step(self,command):
            obs,reward,terminated,truncated,info=super().step(command)
            if self.job['controller']==p.ARMS[1] and self.t==self.job['anchor_step']-9:
                obs['eye_in_hand_rgb']=obs['eye_in_hand_rgb'].copy()
                obs['eye_in_hand_rgb'][8,9,1]^=np.uint8(1)
            return obs,reward,terminated,truncated,info
    adapters.clear()
    def protected_adapter(_):
        obj=ProtectedAdapter(jobs[len(adapters)]);adapters.append(obj);return obj
    blocked=tmp_path/'protected-frame-rejected'
    with pytest.raises(ValueError,match='segmented prefix gate'):
        original.evaluate_dataset(cfg,'handoff',model_loader=loader,initial_loader=initial,adapter_factory=protected_adapter,
            predictor=predictor,weight_checker=weights,source_loader=original.load_prefix,destination=blocked)
    stopped=json.loads((blocked/'failure.json').read_text())
    assert stopped['active']['step']==jobs[1]['anchor_step']-9
    assert stopped['ledger']['counts']['warm_forward']['completed']==9
    assert stopped['ledger']['counts']['episodes']['completed']==1
