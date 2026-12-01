"""Invented HDF5, small blank networks and simulated source episodes only.

The full workflow keeps all actual update and episode counts. Worker entry
points below are test fixtures, never accepted by the research CLI.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import builtins
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from torch import nn

from experiments import libero_v3_source_abc_execution as e
from experiments import run_libero_v3_source_abc as run
from experiments import audit_libero_v3_source_abc as audit
from src.algorithms import libero_bc_fomaml_v3 as algo
from src.skills.libero_pick_place_spt import LearnableLiberoPickPlaceSPT


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__(); self.scale = nn.Parameter(torch.ones(1), requires_grad=False)
        self.register_buffer('running_mean', torch.zeros(1)); self.eval()
    def forward(self, rgb):return (rgb[:, :1, :4, :4].float() / 255 * self.scale).expand(-1, 512, -1, -1)


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.backbone = TinyBackbone(); self.projection = nn.Linear(1, 128)
    def encode_frozen(self, rgb):
        with torch.no_grad():return self.backbone(rgb)


class TinyFrame(nn.Module):
    def __init__(self):super().__init__(); self.linear = nn.Linear(4, 4)
    def forward(self, x, hidden=None):return self.linear(x).relu(), None
    def flatten_parameters(self):pass


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__(); self.visual_encoder = TinyEncoder()
        self.fusion = nn.Sequential(nn.Linear(268, 4), nn.ReLU()); self.recurrent = TinyFrame()
        self.action_head = nn.Linear(4, 7); self.compute_guard = None
        self.config = SimpleNamespace(action_dimension=7)
    def train(self, mode=True):
        super().train(mode); self.visual_encoder.backbone.eval(); return self
    def forward_feature_sequence(self, agent, hand, joint, gripper):
        b, t = agent.shape[:2]; views = []
        for f in [agent, hand]:
            def projection(x):return self.visual_encoder.projection(x[:, :1, :1, :1].reshape(-1, 1))
            x = f.reshape(-1, 512, 4, 4)
            v = projection(x) if self.compute_guard is None else self.compute_guard('spatial_readout', projection, x)
            views.append(v.reshape(b, t, 128))
        x = torch.cat([*views, joint, gripper, torch.zeros_like(joint[..., :3])], -1)
        x, _ = self.recurrent(self.fusion(x)); return self.action_head(x).tanh(), None
    def forward_sequence(self, a, h, j, g):
        b, t = a.shape[:2]; features = []
        for rgb in [a, h]:
            fn = self.visual_encoder.encode_frozen; x = rgb.reshape(-1, 3, 128, 128)
            value = fn(x) if self.compute_guard is None else self.compute_guard('frozen_encoder', fn, x)
            features.append(value.reshape(b, t, 512, 4, 4))
        return self.forward_feature_sequence(*features, j, g)
    def forward_window_step(self, *args):
        value, _ = self.forward_sequence(*(a.unsqueeze(1) for a in args)); return value[:, 0], None, 1


class TinyGenerator(LearnableLiberoPickPlaceSPT):
    def __init__(self, record, model, arm):super().__init__(record, model); self.arm = arm
    def generator_route(self):return tuple((n, p) for n, p in self.named_parameters() if p.requires_grad)
    def _context(self, spi):
        if spi.parameter_binding['task_id'] not in e.science.SOURCES:raise PermissionError('sealed task')
        return super()._context(spi)


def tiny_validate(model):
    e.require(isinstance(model, TinyPolicy) and not model.visual_encoder.backbone.training
        and all(not p.requires_grad and p.grad is None for p in model.visual_encoder.backbone.parameters()), 'tiny frozen contract')
    return tuple((n, p) for n, p in model.named_parameters() if p.requires_grad)


def human_profile(cfg):
    base = run.real_profile(cfg)
    record = SimpleNamespace(skill_family='libero_pick_place_bowl_to_plate', spt_id=next(iter(base['spis'].values())).spt_id,
        version=next(iter(base['spis'].values())).spt_version, static_schema={'context_dimension': 11})
    def factory(seed, public):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed); original = TinyGenerator(record, TinyPolicy(), e.ARMS[0])
        return {a: original if a == e.ARMS[0] else TinyGenerator(record, deepcopy(original.template), a) for a in e.ARMS}
    def blank(seed, public):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed); return TinyPolicy()
    sample = factory(e.SEEDS[0], None)[e.ARMS[0]]
    return dict(name='invented_tiny_only', policy_parameters=sum(p.numel() for _, p in tiny_validate(sample.template)),
        generator_parameters=sum(p.numel() for _, p in sample.generator_route()), factory=factory, blank_policy=blank,
        spis=base['spis'], validate=tiny_validate)


@contextmanager
def human_only(root):
    """Deny reads AND SHA of original research files in every fixture process."""
    saved = builtins.open, io.open, h5py.File, torch.hub.load_state_dict_from_url
    denied = []
    def check(path):
        if isinstance(path, (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(path)).resolve()
            if p.suffix.lower() in ['.pt', '.pth', '.h5', '.hdf5', '.npz', '.npy', '.pruned_init'] and not p.is_relative_to(root.resolve()):
                denied.append(str(p)); raise PermissionError('original research payload denied in synthetic process')
    def opening(opener):
        def call(path, *a, **kw):check(path); return opener(path, *a, **kw)
        return call
    def no_download(*_a, **_k):raise PermissionError('downloads denied')
    builtins.open, io.open, h5py.File = opening(saved[0]), opening(saved[1]), opening(saved[2])
    torch.hub.load_state_dict_from_url = no_download
    try:yield denied
    finally:builtins.open, io.open, h5py.File, torch.hub.load_state_dict_from_url = saved


def setup_human(root):
    root.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(e.science.CONFIG.read_text()); cfg.update(output=str(root / 'output'), checkpoints=str(root / 'checkpoints'), data_root=str(root / 'input'))
    cfg['runtime']['training_and_cache_wall_seconds_max'] = 1200
    cfg['runtime']['closed_loop_wall_seconds_max'] = 1200
    cfg['runtime']['RSS_limit_bytes'] = 8 * 1024**3
    inputs = dict(sources={}, public_weights={})
    manifest = json.loads((e.ROOT / 'configs/libero_spatial_dataset_manifest_v1.json').read_text())
    (root / 'input').mkdir()
    for task in e.science.SOURCES:
        path = root / f'input/{task}.hdf5'
        with h5py.File(path, 'w') as f:
            for demo in range(50):
                group = f.create_group(f'data/demo_{demo}'); obs = group.create_group('obs')
                # Unequal demo lengths test both full and partial final masks.
                length = 3 if demo % 3 else 12
                for camera in ['agentview_rgb', 'eye_in_hand_rgb']:
                    obs.create_dataset(camera, data=np.full((length, 128, 128, 3), task + demo, np.uint8), compression='gzip')
                obs.create_dataset('joint_states', data=np.full((length, 7), task / 100, np.float32))
                obs.create_dataset('gripper_states', data=np.zeros((length, 2), np.float32))
                obs.create_dataset('ee_states', data=np.ones((length, 6), np.float32))
                group.create_dataset('actions', data=np.full((length, 7), .1 + task / 100, np.float32))
                group.attrs['init_state'] = np.ones(92)
        inputs['sources'][str(task)] = {**e.pin(path), 'size_bytes': path.stat().st_size}
    for row in manifest['files']:
        if row['task_id'] in e.science.SOURCES:
            item = inputs['sources'][str(row['task_id'])]
            row.update(path=Path(item['path']).name, size_bytes=item['size_bytes'], sha256=item['sha256'])
    path = root / 'input/public.pth'; torch.save({'invented': torch.ones(1)}, path); inputs['public_weights'] = e.pin(path)
    profile = human_profile(cfg); P, G = profile['policy_parameters'], profile['generator_parameters']
    cfg['budgets'].update(source_gradient_coordinates=4800*P, source_inner_coordinate_writes=1200*P,
        generator_gradient_coordinates=2400*G, generator_optimizer_coordinate_writes=600*G, target_adaptation_coordinate_writes=9000*P)
    for name, value in [('config.json', cfg), ('inputs.json', inputs), ('manifest.json', manifest)]:e.write_new(root / name, value)


class SimulatedNative:
    def __init__(self):self.calls = 0
    def step(self, action):self.calls += 1; return None
    def close(self):pass


class SimulatedAdapter:
    def __init__(self, task, states):self.environment = SimulatedNative(); self.task = task; self.states = states
    def obs(self):
        return dict(agentview_rgb=np.zeros((128, 128, 3), np.uint8), eye_in_hand_rgb=np.zeros((128, 128, 3), np.uint8),
            joint_states=np.full(7, self.task + self.index / 100, np.float32), gripper_states=np.zeros(2, np.float32))
    def reset(self, *, initial_state_index):
        self.index = initial_state_index; self.step_count = 0
        for _ in range(5):self.environment.step(np.zeros(7, np.float32))
        return self.obs(), dict(step_count=0, success=False)
    def step(self, action):
        self.environment.step(action); self.step_count += 1
        return self.obs(), 0., False, self.step_count == 300, dict(step_count=self.step_count, success=False)
    def close(self):self.environment.close()


def human_worker(root, stage):
    cfg = json.loads((root / 'config.json').read_text()); inputs = json.loads((root / 'inputs.json').read_text())
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    with human_only(root) as denied:
        profile = human_profile(cfg); gate = e.PayloadGate()
        if stage == 'train':
            algo.validate_policy = tiny_validate
            ledger = e.BudgetLedger(cfg, 'train')
            with gate.installed():
                e.checked_pin(gate, ledger, 'public_sha', inputs['public_weights'])
                with gate.operation(inputs['public_weights']['path'], 'load'):
                    public = ledger.call('public_load', torch.load, inputs['public_weights']['path'], weights_only=True)
                manifest = json.loads((root / 'manifest.json').read_text())
                def loader(*args):return run.FeatureCache(*args, manifest=manifest)
                result = run.train_core(cfg, inputs, profile, public, gate=gate, ledger=ledger, device=torch.device('cpu'), cache_factory=loader)
        elif stage == 'eval':
            training = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
            def initial(task):return np.arange(20)[:, None], dict(numeric_rows_decoded=list(range(20)),
                skipped_rows_numerically_decoded=[], used_pickle_or_torch_deserialization=False)
            with gate.installed():
                result = run.eval_core(cfg, training, profile, None, gate=gate, ledger=e.BudgetLedger(cfg, 'eval'),
                    device=torch.device('cpu'), initial_loader=initial, adapter_factory=SimulatedAdapter)
        else:
            from experiments.libero_action_component_audit_execution import zero_update_guard
            training = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
            with gate.installed(), zero_update_guard():
                if stage == 'train-audit':
                    result = audit.audit_training(cfg, training, profile, None, gate=gate, expected_inputs=inputs)
                else:
                    raw = json.loads((Path(cfg['output']) / 'eval/evaluation.json').read_text())
                    result = audit.audit_evaluation(cfg, raw, training, gate=gate, expected_profile=profile['name'])
                    journal = [json.loads(line) for line in (Path(cfg['output']) / 'eval/episodes.jsonl').read_text().splitlines()]
                    assert journal == raw['rows']
            e.write_new(root / (stage + '.json'), dict(**result, pid=os.getpid(), original_payload_reads=0, human_only=True))
        assert not denied
        print(json.dumps(dict(stage=stage, status=result['status'], pid=os.getpid())), flush=True)


@pytest.fixture(scope='module')
def complete_human(tmp_path_factory):
    root = Path(os.environ['KECRL_ABC_HUMAN_ROOT']) if 'KECRL_ABC_HUMAN_ROOT' in os.environ else tmp_path_factory.mktemp('abc-parent') / 'full'
    with human_only(root):setup_human(root)
    processes = []
    for stage in ['train', 'train-audit', 'eval', 'eval-audit']:
        with (root / (stage + '.log')).open('x') as handle:
            result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(root), stage], cwd=e.ROOT,
                env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(e.ROOT)}, stdout=handle, stderr=subprocess.STDOUT, timeout=1200)
        assert result.returncode == 0, (root / (stage + '.log')).read_text()[-6000:]
        processes.append(stage)
    proof = dict(status='invented_complete_double_fold_ABC_pipeline', root=str(root), stages=processes,
        train_audit=e.pin(root / 'train-audit.json'), eval_audit=e.pin(root / 'eval-audit.json'),
        original_research_payload_reads=0, real_native_steps=0, real_optimizer_updates=0)
    e.write_new(root / 'human-completion.json', proof)
    return root


def test_full_double_fold_real_updates_and_maximum_simulated_episode_envelope(complete_human):
    root = complete_human
    train = json.loads((root / 'train-audit.json').read_text()); evaluation = json.loads((root / 'eval-audit.json').read_text())
    assert train['pid'] != evaluation['pid'] != os.getpid()
    assert train['actual_operations']['source_outer'] == 600
    assert train['actual_operations']['source_data_gradients'] == 4800
    assert train['actual_operations']['generator_vjp'] == 2400
    assert train['actual_operations']['target_updates'] == 9000
    assert evaluation['actual_operations']['episodes'] == 360
    assert evaluation['actual_operations']['native_steps'] == 109800
    assert not evaluation['decision']['passed']
    assert not evaluation['decision']['validation_authorized']
    assert not evaluation['decision']['heldout_authorized']


@pytest.mark.parametrize('task', [2, 6, 5, 8, 9, -1, True])
@pytest.mark.parametrize('role', ['meta_support', 'meta_query', 'qualification', 'final'])
def test_sealed_tasks_never_admitted(task, role):
    with pytest.raises((ValueError, PermissionError)):e.FoldAccess(0, []).admit(task, role)


def test_fold_barriers_precede_probe_even_hash_and_query():
    gate = e.FoldAccess(0, [])
    with pytest.raises(ValueError):gate.admit(0, 'meta_support')
    for s in e.SEEDS:
        for a in e.ARMS[1:]:gate.source_complete(s, a, 50)
    gate.admit(0, 'meta_support')
    with pytest.raises(ValueError):gate.admit(0, 'meta_query')
    for s in e.SEEDS:
        for a in e.ARMS:gate.target_complete(s, a, 500)
    gate.admit(0, 'meta_query')
    with pytest.raises(ValueError):gate.admit(0, 'meta_support')


@pytest.mark.parametrize('key', ['source_outer', 'source_data_gradients', 'generator_vjp', 'target_updates', 'native_steps'])
def test_budget_stops_before_work(key):
    from experiments.libero_formal_execution import Ledger
    ledger = Ledger({key: 1}); seen = []
    ledger.call(key, seen.append, 1)
    with pytest.raises(RuntimeError):ledger.call(key, seen.append, 2)
    assert seen == [1] and ledger.counts[key] == dict(attempted=1, completed=1)


def test_source_rng_order_is_support_before_query_per_ascending_task():
    sizes = {'7:meta_query': 20, '1:meta_support': 30, '7:meta_support': 30, '1:meta_query': 20}
    seed, probe = e.SEEDS[0], 0
    rng = torch.Generator().manual_seed(seed + 1000003)
    expected = {k: torch.randint(sizes[k], (8,), generator=rng).tolist() for k in
        ['1:meta_support', '1:meta_query', '7:meta_support', '7:meta_query']}
    assert run.schedule(seed, probe, sizes, source=True)[0] == expected


def test_execution_claim_cannot_be_reused_after_early_stop(tmp_path):
    cfg = dict(output=str(tmp_path / 'new-output'))
    e.claim_stage(cfg, 'train', dict(path='invented', sha256='0' * 64))
    with pytest.raises(FileExistsError):e.claim_stage(cfg, 'train', dict(path='invented', sha256='0' * 64))
    assert not (Path(cfg['output']) / 'train').exists()


@pytest.mark.parametrize('field', ['obs/ee_states', 'states', 'obs/camera_depth'])
def test_unadmitted_hdf_members_blocked(field, tmp_path):
    path = tmp_path / 'invented.hdf5'
    with h5py.File(path, 'w') as f:f.create_dataset('data/demo_0/obs/agentview_rgb', data=np.zeros((2, 1)))
    ledger = e.Ledger(dict(hdf5_opens=1, hdf5_slices=1))
    with e.hdf_guard(path, 'meta_support', ledger, []), h5py.File(path, 'r') as f:
        with pytest.raises(PermissionError):f['data/demo_0/' + field]


@pytest.mark.parametrize('failure', ['action_t0', 'query_demo', 'attribute', 'direct', 'array', 'unplanned_slice'])
def test_causal_slice_and_bypass_fail_closed(failure, tmp_path):
    path = tmp_path / 'human.hdf5'
    with h5py.File(path, 'w') as f:
        d = f.create_dataset('data/demo_0/actions', data=np.zeros((3, 7))); d.attrs['secret'] = 1
        f.create_dataset('data/demo_30/actions', data=np.zeros((3, 7)))
    ledger = e.Ledger(dict(hdf5_opens=1, hdf5_slices=1))
    with e.hdf_guard(path, 'meta_support', ledger, [], []), h5py.File(path, 'r') as f:
        with pytest.raises((ValueError, PermissionError)):
            if failure == 'query_demo':f['data/demo_30/actions']
            else:
                d = f['data/demo_0/actions']
                if failure == 'action_t0':d[0:1]
                elif failure == 'attribute':d.attrs['secret']
                elif failure == 'direct':d.read_direct(np.empty((3, 7)))
                elif failure == 'array':np.asarray(d)
                else:d[1:2]


@pytest.mark.parametrize('field', ['source_outer', 'source_inner', 'target_updates', 'generator_vjp'])
def test_tampered_actual_budget_rejected(field, complete_human):
    root = complete_human; cfg = json.loads((root / 'config.json').read_text())
    raw = json.loads((root / 'output/train/training.json').read_text()); raw['ledger']['counts'][field]['completed'] -= 1
    profile = human_profile(cfg)
    with human_only(root), e.PayloadGate().installed() as gate, pytest.raises(ValueError):
        audit.audit_training(cfg, raw, profile, None, gate=gate, expected_inputs=json.loads((root / 'inputs.json').read_text()))


@pytest.mark.parametrize('condition', ['t0', 'demo', 'fold_order', 'source_trace', 'sampler'])
def test_tampered_provenance_rejected(condition, complete_human):
    root = complete_human; cfg = json.loads((root / 'config.json').read_text())
    raw = json.loads((root / 'output/train/training.json').read_text())
    if condition == 't0':raw['folds'][0]['caches'][0]['windows'][0]['start'] = 0
    elif condition == 'demo':raw['folds'][0]['caches'][0]['windows'][0]['demonstration_index'] = 49
    elif condition == 'fold_order':raw['events'][0]['task'] = 0
    elif condition == 'source_trace':raw['autograd_trace'][0]['task'] = 0
    else:raw['targets'][0]['batch_plan'][0]['support'][0] = 999
    with human_only(root), e.PayloadGate().installed() as gate, pytest.raises(ValueError):
        audit.audit_training(cfg, raw, human_profile(cfg), None, gate=gate, expected_inputs=json.loads((root / 'inputs.json').read_text()))


@pytest.mark.parametrize('condition', ['net5', 'seed_regression', 'one_winning_seed', 'probe_regression', 'pass'])
def test_independent_continuation_thresholds(condition):
    rows = [dict(**r, success=False) for r in e.science.episodes()]
    for r in rows:
        if r['arm'] == e.ARMS[1] and r['initial_state_index'] < (1 if condition == 'net5' else 2):r['success'] = True
        if condition == 'one_winning_seed' and r['arm'] == e.ARMS[1] and r['seed'] != e.SEEDS[0]:r['success'] = False
        if condition == 'seed_regression' and r['arm'] != e.ARMS[1] and r['seed'] == e.SEEDS[0]:r['success'] = True
        if condition == 'probe_regression' and r['arm'] != e.ARMS[1] and r['probe_task'] == 0 and r['initial_state_index'] < 5:r['success'] = True
    if condition == 'net5':next(r for r in rows if r['success'])['success'] = False
    assert audit.independent_decision(rows) == e.science.decision(rows)
    assert audit.independent_decision(rows)['passed'] is (condition == 'pass')


def test_eval_binding_refused_without_actual_training_completion():
    from experiments.execute_libero_v3_source_abc import prepare
    with pytest.raises((FileNotFoundError, ValueError)):prepare('eval', [])
    assert not e.binding_path('eval').exists()


def test_actual_full_v3_source_routes_through_monitor_without_frozen_gradients():
    torch.set_num_threads(1)
    cfg = json.loads(e.science.CONFIG.read_text()); profile = run.real_profile(cfg)
    generators = profile['factory'](371, None)
    ledger = e.BudgetLedger(cfg, 'train'); monitor = e.ComputeMonitor(ledger, profile)
    b = dict(agentview_features=torch.zeros(1, 1, 512, 4, 4), eye_in_hand_features=torch.zeros(1, 1, 512, 4, 4),
        joint_states=torch.zeros(1, 1, 7), gripper_states=torch.zeros(1, 1, 2), actions=torch.ones(1, 1, 7) * .1,
        valid_mask=torch.ones(1, 1, dtype=torch.bool))
    with monitor.installed():
        for arm in e.ARMS[1:]:
            generator = generators[arm]; monitor.hook_generator(generator)
            learner = algo.LiberoBCFirstOrderLearnerV3(generator, probe_task=0)
            before = e.frozen_hash(generator.template)
            with monitor.scope('source', probe=0, seed=371, arm=arm, update=0):
                monitor.optimizer_ids = tuple(id(p) for _, p in learner.route)
                learner.step([algo.LiberoBCMetaTask(profile['spis'][t], b, b) for t in [1, 3, 4, 7]], arm)
            assert e.frozen_hash(generator.template) == before
    assert ledger.counts['source_outer']['completed'] == 2
    assert ledger.counts['source_data_gradients']['completed'] == 16
    assert ledger.counts['generator_vjp']['completed'] == 8
    assert ledger.counts['source_inner']['completed'] == 4
    assert all(p.grad is None for g in generators.values() for p in g.template.visual_encoder.backbone.parameters())


@pytest.mark.parametrize('kind', ['tensor', 'engine', 'grad', 'Adam'])
def test_unscoped_compute_rejected_before_work(kind):
    cfg = json.loads(e.science.CONFIG.read_text()); profile = human_profile(cfg)
    monitor = e.ComputeMonitor(e.BudgetLedger(cfg, 'train'), profile)
    p = nn.Parameter(torch.ones(1)); optimizer = torch.optim.Adam([p])
    with monitor.installed(), pytest.raises(ValueError):
        if kind == 'tensor':(p * 2).sum().backward()
        elif kind == 'engine':torch.autograd.backward((p * 2).sum())
        elif kind == 'grad':torch.autograd.grad((p * 2).sum(), (p,), allow_unused=False, create_graph=False)
        else:optimizer.step()
    assert p.grad is None and float(p) == 1


@pytest.mark.parametrize('condition', ['frozen', 'Adam_step', 'moment', 'zeroXYZ', 'initial_hash'])
def test_checkpoint_tensor_and_optimizer_tampering(condition, complete_human):
    root = complete_human; cfg = json.loads((root / 'config.json').read_text()); profile = human_profile(cfg)
    raw = json.loads((root / 'output/train/training.json').read_text()); row = raw['targets'][0]
    with human_only(root), e.PayloadGate().installed() as gate:
        cp = e.load_checkpoint(row['checkpoint'], gate)
        if condition == 'frozen':cp['state_dict']['visual_encoder.backbone.scale'].add_(1)
        elif condition == 'Adam_step':cp['optimizer']['state'][0]['step'].add_(1)
        elif condition == 'moment':cp['optimizer']['state'][0]['exp_avg'].fill_(float('nan'))
        elif condition == 'zeroXYZ':cp['state_dict']['fusion.0.weight'][:, -1].add_(1)
        else:cp['initial_hash'] = '0' * 64
        model = profile['factory'](row['seed'], None)[row['arm']].instantiate(profile['spis'][row['probe']]).policy
        with pytest.raises(ValueError):audit.checkpoint_check(cp, model, dict(probe=row['probe'], seed=row['seed'], arm=row['arm']), 500, model, audit.Checks())


@pytest.mark.parametrize('condition', ['wrong_action', 'extra_zero', 'unadmitted'])
def test_native_step_interception(condition):
    adapter = SimulatedAdapter(0, np.arange(20)); ledger = e.Ledger(e.caps(json.loads(e.science.CONFIG.read_text()), 'eval'))
    with run.evaluation_native_guard(adapter, ledger) as state:
        if condition == 'extra_zero':state.update(resetting=True, zeros=5)
        if condition == 'wrong_action':state['pending'] = np.ones(7, np.float32)
        with pytest.raises(ValueError):adapter.environment.step(np.zeros(7, np.float32))
    assert adapter.environment.calls == 0 and ledger.counts['native_steps']['attempted'] == 0


if __name__ == '__main__':human_worker(Path(sys.argv[1]), sys.argv[2])
