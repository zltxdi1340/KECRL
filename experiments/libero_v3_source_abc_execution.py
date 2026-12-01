"""Source-only stage admission, fold order, HDF fields and actual compute budgets."""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import importlib.metadata
import json
import os
from pathlib import Path
import re
import resource
import sys

import numpy as np

from experiments import libero_v3_source_abc_protocol as science
from experiments.libero_formal_execution import Ledger
from experiments.libero_action_component_audit_execution import PayloadGate
from experiments.run_libero_pretrained_vision_control import tensor_hash

ROOT, require, pin, write_new = science.ROOT, science.require, science.pin, science.write_new
ARMS, SEEDS = science.ARMS, science.SEEDS
CODE = ['experiments/libero_v3_source_abc_execution.py', 'experiments/run_libero_v3_source_abc.py',
    'experiments/audit_libero_v3_source_abc.py', 'experiments/execute_libero_v3_source_abc.py']
CONTRACT = ROOT / 'configs/libero-v3-source-abc-execution-contract_v1.json'
SHAPES = dict(agentview_rgb=(128, 128, 3), eye_in_hand_rgb=(128, 128, 3), joint_states=(7,), gripper_states=(2,))


def declared_inputs(cfg):
    dataset = json.loads((ROOT / 'configs/libero_spatial_dataset_manifest_v1.json').read_text())
    split = json.loads((ROOT / 'configs/libero_spatial_transfer_split_candidate_v1.json').read_text())
    banks = {r['task_id']: r for r in split['initial_state_files']}
    initial_root = ROOT / 'third_party/LIBERO/libero/libero/init_files'
    sources = {}
    for row in dataset['files']:
        if row['task_id'] in science.SOURCES:
            sources[str(row['task_id'])] = dict(path=str((Path(cfg['data_root']) / row['path']).resolve()),
                sha256=row['sha256'], size_bytes=row['size_bytes'])
    require(set(sources) == {str(t) for t in science.SOURCES}, 'exact five source declarations required')
    return dict(sources=sources, public_weights=cfg['public_weight_pin_declared_not_rehashed'],
        initial_banks={str(t): {**banks[t], 'path': str((initial_root / banks[t]['path']).resolve())} for t in [0, 1]})


def caps(cfg, stage):
    b = cfg['budgets']
    if stage == 'train':
        return dict(generator_instances=18, cache_models=2, source_outer=600, source_data_gradients=4800, generator_vjp=2400, source_inner=1200,
            target_updates=9000, target_backward=9000, source_forward=4800, target_forward=9000,
            query_forward=b['target_query_forwards_max'], spatial_readout=b['spatial_readout_calls_training_and_query_max'],
            cache_encoder=b['frozen_encoder_calls_cache_max'], cache_image_rows=b['frozen_encoder_image_rows_cache_max'],
            window_cache=20, dataset_items=b['dataset_items_max'], hdf5_opens=40, hdf5_slices=b['hdf5_slice_calls_max'],
            source_sha=10, public_sha=1, public_load=1, source_checkpoints=12, target_checkpoints=18,
            source_gradient_coordinates=b['source_gradient_coordinates'], generator_gradient_coordinates=b['generator_gradient_coordinates'],
            source_inner_coordinates=b['source_inner_coordinate_writes'], source_outer_coordinates=b['generator_optimizer_coordinate_writes'],
            target_update_coordinates=b['target_adaptation_coordinate_writes'], frozen_checks=6100,
            initial_reads=0, native_steps=0, sealed_role_reads=0)
    require(stage == 'eval', 'unknown ABC stage')
    return dict(models=18, checkpoint_sha=18, checkpoint_load=18, weight_checks=36, adapters=18, resets=360,
        episodes=360, stabilization_steps=1800, native_steps=109800, policy_forward=108000, policy_actions=108000,
        frozen_encoder=216000, spatial_readout=216000, observations=108360, initial_reads=2, numeric_rows=40,
        hdf5_reads=0, backwards=0, optimizer_updates=0, extra_render_calls=0, sealed_role_reads=0)


def binding_path(stage):
    require(stage in ['train', 'eval'], 'source stages only')
    return ROOT / f'configs/libero-v3-source-abc-{stage}-binding_v1.json'


def contract(cfg):
    return dict(kind='v3_source_ABC_execution_contract', science=pin(science.CONFIG),
        fold_order=[0, 1], probe_first_payload_after='all6 source B/C generators of this fold complete50',
        probe_query_after='all9 target policies of this fold complete500',
        feature_cache_shared_across_arms=True, caches_cross_fold=False,
        target_initializer='G_omega(z) on CPU; copy initialized policy to GPU before first training forward',
        train_caps=caps(cfg, 'train'), eval_caps=caps(cfg, 'eval'), declared_inputs=declared_inputs(cfg),
        no_payload_SHA_or_reads_during_binding=True, no_automatic_retry=True,
        later_stage_unlock=False, historical_result_mixing=False, model_factory='fixed_v3_only_in_real_entry',
        training_audit=dict(checkpoint_reads_max=30, public_weight_reads_max=1, HDF5_reads=0, model_forwards=0,
            numerical_gradient_reexecution=False, source_slices_and_actual_autograd_trace_recomputed=True),
        eval_audit=dict(episodes=360, original_initial_bank_reads=0, model_forwards=0, native_steps=0),
        launch='explicit stage command required; preparing binding performs no research work')


def preflight(config, binding, stage):
    cfg, frozen = science.validate_freeze(config, science.FREEZE)
    b = json.loads(Path(binding).read_text())
    require(b['status'] == 'bound_before_v3_source_payload' and b['stage'] == stage
        and b['science'] == pin(config) and b['scientific_freeze'] == pin(science.FREEZE), 'new source execution binding required')
    require(b['contract'] == pin(CONTRACT) and json.loads(CONTRACT.read_text()) == contract(cfg), 'source execution contract changed')
    require(b['declared_payload_pins'] == declared_inputs(cfg) and b['payload_SHA_or_reads_during_binding'] == 0
        and b['real_optimizer_updates_before_binding'] == b['real_native_steps_before_binding'] == 0, 'pre-payload declarations changed')
    for item in b['code_dependencies']:
        require(science.is_code_or_definition_path(item['path']), 'execution closure cannot hash research artifacts')
    validation_root = ROOT / 'logs/libero-v3-source-abc-execution-20261123-v1'
    for item in b['validation']:
        require(Path(item['path']).parent == validation_root and Path(item['path']).suffix in ['.log', '.xml', '.json'],
            'only current-phase human/runtime validation may be hashed')
    for item in b['code_dependencies'] + b['validation']:
        require(Path(item['path']).suffix.lower() not in ['.h5', '.hdf5', '.pth', '.pt', '.npz', '.npy', '.pruned_init'], 'no payload hashing in stage preflight')
        require(pin(item['path']) == item, 'execution dependency changed: ' + item['path'])
    closure = {r['path']: r['sha256'] for r in b['code_dependencies']}
    require({r['path']: r['sha256'] for r in frozen['dependencies']}.items() <= closure.items(), 'scientific component closure missing')
    for name in CODE:
        require(closure.get(str(ROOT / name)) == pin(ROOT / name)['sha256'], 'unbound ABC execution code')
    a = b['authorization']; require(pin(a['path']) == a, 'stage authority changed')
    grant = json.loads(Path(a['path']).read_text())
    require(grant == dict(user_approved_binding_preparation=True, stage=stage, science=pin(config), contract=pin(CONTRACT),
        scope='source_only', tasks=science.SOURCES if stage == 'train' else [0, 1], caps=caps(cfg, stage),
        support_demonstrations=list(range(30)), query_demonstrations=list(range(30, 50)), initial_indices=[] if stage == 'train' else list(range(20)),
        sealed_roles=[], physical_gpu=0, float32=True, TF32=False, AMP=False, no_automatic_retry=True,
        launch_instruction='Preparation only in Step2; real stage must be explicitly invoked later.'), 'stage scope differs')
    if stage == 'eval':
        item = b['training_completion']; require(pin(item['path']) == item, 'training receipt changed')
        proof = json.loads(Path(item['path']).read_text())
        base = Path(cfg['output']) / 'train'
        require(proof == dict(status='complete_independently_audited_v3_ABC_training', training=pin(base / 'training.json'),
            audit=pin(base / 'independent-audit.json')), 'audited training required before eval')
    return cfg, b


def bump(ledger, key, amount=1):
    ledger.begin(key, amount); ledger.finish(key, amount)


class BudgetLedger(Ledger):
    def __init__(self, cfg, stage):
        self.cfg = cfg
        super().__init__(caps(cfg, stage), seconds=cfg['runtime']['training_and_cache_wall_seconds_max' if stage == 'train' else 'closed_loop_wall_seconds_max'])

    def check_time(self):
        super().check_time()
        require(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 <= self.cfg['runtime']['RSS_limit_bytes'], 'RSS cap exceeded')
        torch = sys.modules.get('torch')
        if torch is not None and torch.cuda.is_initialized():
            require(torch.cuda.max_memory_allocated() <= self.cfg['runtime']['CUDA_allocated_limit_bytes'], 'CUDA allocated cap exceeded')


class FoldAccess:
    def __init__(self, probe, events):
        require(type(probe) is int and probe in [0, 1], 'source probes0/1 only')
        self.probe, self.events = probe, events
        self.source_done, self.target_done, self.reads = set(), set(), set()

    def admit(self, task, role):
        require(type(task) is int and task in science.SOURCES, 'non-source task denied')
        require(role in ['meta_support', 'meta_query'], 'qualification/reserved/private role denied')
        if task == self.probe:
            require(len(self.source_done) == 6, 'probe zero-contact barrier: source generators incomplete')
            if role == 'meta_query':require(len(self.target_done) == 9, 'probe query before all9 final500 fits')
        require((task, role) not in self.reads, 'cache may only be constructed once per fold/role')
        self.reads.add((task, role)); self.events.append(dict(event='cache_admitted', probe=self.probe, task=task, role=role))

    def source_complete(self, seed, arm, updates):
        require(seed in SEEDS and arm in ARMS[1:] and updates == 50 and (seed, arm) not in self.source_done, 'actual source50 receipt required')
        self.source_done.add((seed, arm)); self.events.append(dict(event='source50_complete', probe=self.probe, seed=seed, arm=arm))

    def target_complete(self, seed, arm, updates):
        require(len(self.source_done) == 6 and seed in SEEDS and arm in ARMS and updates == 500
            and (seed, arm) not in self.target_done, 'actual target500 receipt required')
        self.target_done.add((seed, arm)); self.events.append(dict(event='target500_complete', probe=self.probe, seed=seed, arm=arm))


@contextmanager
def hdf_guard(path, role, ledger, slices, expected_slices=None):
    import h5py
    allowed = range(30) if role == 'meta_support' else range(30, 50)
    def admit(name):
        if name in ['/', '/data']:return
        match = re.fullmatch(r'/data/demo_(\d+)(?:/obs(?:/(agentview_rgb|eye_in_hand_rgb|joint_states|gripper_states))?|/(actions))?', name)
        if not match or int(match[1]) not in allowed:raise PermissionError('HDF role/field denied: ' + name)
    saved = h5py.File, h5py.Group.__getitem__, h5py.Dataset.__getitem__, h5py.AttributeManager.__getitem__, h5py.Dataset.__array__, h5py.Dataset.read_direct
    def opening(name, mode='r', *args, **kwargs):
        require(str(Path(name).resolve()) == str(Path(path).resolve()) and mode == 'r', 'one admitted read-only source file')
        return ledger.call('hdf5_opens', saved[0], name, mode, *args, **kwargs)
    def get(group, name):
        require(isinstance(name, (str, bytes)), 'explicit HDF member required')
        if isinstance(name, bytes):name = name.decode()
        admit(name if name.startswith('/') else group.name.rstrip('/') + '/' + name)
        result = saved[1](group, name); admit(result.name); return result
    def slicing(dataset, key):
        admit(dataset.name)
        require(isinstance(key, slice) and key.step in [None, 1] and type(key.start) is int and type(key.stop) is int
            and key.start >= (1 if dataset.name.endswith('/actions') else 0) and key.stop > key.start, 'causal contiguous source slice required')
        item = dict(member=dataset.name, start=key.start, stop=key.stop)
        if expected_slices is not None:
            require(bool(expected_slices) and item == expected_slices.pop(0), 'unplanned source slice/order')
        slices.append(item)
        return ledger.call('hdf5_slices', saved[2], dataset, key)
    def deny(*args, **kwargs):raise PermissionError('HDF attributes, array bypass and read_direct denied')
    h5py.File, h5py.Group.__getitem__, h5py.Dataset.__getitem__ = opening, get, slicing
    h5py.AttributeManager.__getitem__, h5py.Dataset.__array__, h5py.Dataset.read_direct = deny, deny, deny
    try:yield
    finally:
        h5py.File, h5py.Group.__getitem__, h5py.Dataset.__getitem__, h5py.AttributeManager.__getitem__, h5py.Dataset.__array__, h5py.Dataset.read_direct = saved


def frozen_hash(model):
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return tensor_hash({n: v for n, v in model.state_dict().items() if n not in names})


def cpu_copy(value):
    import torch
    if torch.is_tensor(value):return value.detach().cpu().clone()
    if isinstance(value, dict):return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):return type(value)(cpu_copy(v) for v in value)
    return value


class ComputeMonitor:
    """Observe actual autograd/Adam/manual-SGD calls, not declared loop totals."""
    def __init__(self, ledger, profile):
        self.ledger, self.profile = ledger, profile
        self.active = None; self.frame = None; self.trace = []; self.last_policy = None

    def check_frozen(self, model):
        return self.ledger.call('frozen_checks', frozen_hash, model)

    @contextmanager
    def scope(self, kind, **identity):
        require(self.active is None, 'nested compute scope')
        self.active = dict(kind=kind, **identity); self.temp = None
        self.source_tasks = 0
        try:yield
        finally:self.active = None; self.temp = None

    def register(self, model):
        import torch
        require(self.active and self.active['kind'] in ['source', 'target'], 'Policy construction outside training scope')
        route = tuple((n, p) for n, p in model.named_parameters() if p.requires_grad)
        require(sum(p.numel() for _, p in route) == self.profile['policy_parameters'], 'Policy coordinate budget differs')
        self.last_policy = model
        self.initial_policy_hash = tensor_hash(model.state_dict()) if self.active['kind'] == 'target' else None
        self.initial_frozen_hash = self.check_frozen(model) if self.active['kind'] == 'target' else None
        if self.active['kind'] == 'source':
            self.temp = dict(model=model, params=tuple(p for _, p in route), calls=0, writes=set(), inner=False,
                frozen=self.check_frozen(model))
        raw = model.forward_feature_sequence
        def forward(agent, *args):
            require(self.frame is None and self.active is not None, 'unadmitted policy forward')
            key = {'source': 'source_forward', 'target': 'target_forward', 'query': 'query_forward'}[self.active['kind']]
            self.frame = dict(rows=int(agent.shape[0] * agent.shape[1]), readouts=0)
            try:
                value = self.ledger.call(key, raw, agent, *args)
                require(self.frame['readouts'] == 2, 'two visual readouts required')
                return value
            finally:self.frame = None
        def guard(key, fn, *args, **kwargs):
            require(key == 'spatial_readout' and self.frame is not None and self.frame['readouts'] < 2, 'extra encoder/readout forbidden')
            require(tuple(args[0].shape) == (self.frame['rows'], 512, 4, 4), 'readout shape differs')
            self.frame['readouts'] += 1
            return self.ledger.call('spatial_readout', fn, *args, **kwargs)
        def deny(*_a, **_k):raise PermissionError('training/query uses admitted detached features only')
        model.forward_feature_sequence = forward; model.forward_sequence = deny
        model.visual_encoder.encode_frozen = deny; model.visual_encoder.backbone.forward = deny
        model.compute_guard = guard
        return model

    def hook_generator(self, generator):
        original = generator.instantiate
        def instantiate(spi):
            target = self.active and self.active['kind'] == 'target'
            if target:require(all(p.device.type == 'cpu' for p in generator.parameters()), 'canonical target initializer must run on CPU')
            item = original(spi)
            if target:item.policy.to(self.target_device)
            self.register(item.policy)
            if self.temp is not None:self.temp['task'] = spi.parameter_binding['task_id']
            return item
        generator.instantiate = instantiate

    @contextmanager
    def installed(self):
        import torch
        original_grad, original_step, original_backward, original_add = torch.autograd.grad, torch.optim.Adam.step, torch.Tensor.backward, torch.Tensor.add_
        original_engine_backward = torch.autograd.backward
        engine_admitted = False
        def grad(*args, **kwargs):
            require(self.active and self.active['kind'] == 'source' and self.temp is not None, 'functional gradient outside source scope')
            parameters = tuple(args[1] if len(args) > 1 else kwargs['inputs'])
            require(all(p.requires_grad for p in parameters) and kwargs.get('allow_unused') is False
                and kwargs.get('create_graph') is False, 'strict trainable first-order gradient required')
            vjp = 'grad_outputs' in kwargs; key = 'generator_vjp' if vjp else 'source_data_gradients'
            coordinates = sum(p.numel() for p in parameters)
            expected = self.profile['generator_parameters' if vjp else 'policy_parameters']
            require(coordinates == expected, 'actual autograd coordinates differ')
            if vjp:
                require(self.temp['calls'] == 2, 'VJP before support/query gradients')
                require(all(not g.requires_grad for g in kwargs['grad_outputs']), 'VJP must use detached first-order query gradients')
                require(tuple(map(id, parameters)) == self.optimizer_ids, 'VJP generator identity differs')
                require(self.check_frozen(self.temp['model']) == self.temp['frozen'], 'inner/query frozen state changed')
                require(not self.temp.get('pulled', False), 'duplicate generator VJP')
            else:
                require(tuple(map(id, parameters)) == tuple(map(id, self.temp['params'])) and self.temp['calls'] < 2, 'data-gradient route/order differs')
                if self.temp['calls'] == 1:
                    expected_writes = len(parameters) if self.active['arm'] == ARMS[1] else 0
                    require(len(self.temp['writes']) == expected_writes, 'manual inner SGD coverage differs')
            coordinate_key = 'generator_gradient_coordinates' if vjp else 'source_gradient_coordinates'
            self.ledger.begin(key); self.ledger.begin(coordinate_key, coordinates)
            values = original_grad(*args, **kwargs)
            self.ledger.finish(key); self.ledger.finish(coordinate_key, coordinates)
            if not vjp:self.temp['calls'] += 1
            else:self.temp['pulled'] = True; self.source_tasks += 1
            self.trace.append(dict(**self.active, operation=key, task=self.temp['task'], coordinates=coordinates))
            return values
        def add(tensor, *args, **kwargs):
            if self.active and self.active['kind'] == 'source' and self.temp is not None and id(tensor) in {id(p) for p in self.temp['params']}:
                require(self.active['arm'] == ARMS[1] and self.temp['calls'] == 1 and id(tensor) not in self.temp['writes'], 'extra/incorrect inner update')
                if not self.temp['inner']:self.ledger.begin('source_inner'); self.temp['inner'] = True
                self.ledger.begin('source_inner_coordinates', tensor.numel())
                value = original_add(tensor, *args, **kwargs)
                self.ledger.finish('source_inner_coordinates', tensor.numel()); self.temp['writes'].add(id(tensor))
                if len(self.temp['writes']) == len(self.temp['params']):self.ledger.finish('source_inner')
                return value
            return original_add(tensor, *args, **kwargs)
        def step(optimizer, *args, **kwargs):
            require(self.active and self.active['kind'] in ['source', 'target'], 'optimizer outside admitted stage')
            params = tuple(p for group in optimizer.param_groups for p in group['params'])
            kind = self.active['kind']; n = sum(p.numel() for p in params)
            require(n == self.profile['generator_parameters' if kind == 'source' else 'policy_parameters'] and all(p.requires_grad for p in params), 'optimizer route differs')
            expected_ids = self.optimizer_ids if kind == 'source' else tuple(id(p) for p in self.last_policy.parameters() if p.requires_grad)
            require(tuple(map(id, params)) == expected_ids, 'optimizer parameter identities differ')
            if kind == 'source':require(self.source_tasks == 4, 'source Adam requires exactly four task pullbacks')
            key, coordinates = ('source_outer', 'source_outer_coordinates') if kind == 'source' else ('target_updates', 'target_update_coordinates')
            self.ledger.begin(key); self.ledger.begin(coordinates, n)
            value = original_step(optimizer, *args, **kwargs)
            self.ledger.finish(key); self.ledger.finish(coordinates, n)
            self.trace.append(dict(**self.active, operation=key, coordinates=n))
            return value
        def backward(tensor, *args, **kwargs):
            nonlocal engine_admitted
            require(self.active and self.active['kind'] == 'target', 'backward outside target adaptation')
            require(not engine_admitted, 'nested backward forbidden')
            engine_admitted = True
            try:return original_backward(tensor, *args, **kwargs)
            finally:engine_admitted = False
        def engine_backward(*args, **kwargs):
            require(engine_admitted, 'direct autograd.backward bypass forbidden')
            return self.ledger.call('target_backward', original_engine_backward, *args, **kwargs)
        torch.autograd.grad, torch.optim.Adam.step, torch.Tensor.backward, torch.Tensor.add_ = grad, step, backward, add
        torch.autograd.backward = engine_backward
        try:yield self
        finally:
            torch.autograd.grad, torch.optim.Adam.step, torch.Tensor.backward, torch.Tensor.add_ = original_grad, original_step, original_backward, original_add
            torch.autograd.backward = original_engine_backward


def runtime(cfg):
    require(os.path.ismount('/data') and os.access(ROOT / 'results', os.W_OK), 'persistent /data required')
    r = cfg['runtime']
    for k in ['CUDA_VISIBLE_DEVICES', 'MUJOCO_EGL_DEVICE_ID', 'MUJOCO_GL']:require(os.environ.get(k) == r[k], 'runtime differs: ' + k)
    require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and all(os.environ.get(k) == '1' for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']), 'deterministic thread/runtime environment differs')
    for k, v in cfg['versions'].items():require(importlib.metadata.version(k) == v, 'runtime package differs: ' + k)
    require(sys.version.split()[0] == '3.10.22', 'Python runtime differs')
    import torch
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    gpu = idle_gpu(0); require(gpu['target_gpu'][1] == r['GPU_UUID'], 'GPU0 UUID differs')
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.set_default_dtype(torch.float32)
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one selected GPU required')
    return torch.device('cuda:0'), gpu


def authorization(cfg, stage):
    return dict(user_approved_binding_preparation=True, stage=stage, science=pin(science.CONFIG), contract=pin(CONTRACT),
        scope='source_only', tasks=science.SOURCES if stage == 'train' else [0, 1], caps=caps(cfg, stage),
        support_demonstrations=list(range(30)), query_demonstrations=list(range(30, 50)), initial_indices=[] if stage == 'train' else list(range(20)),
        sealed_roles=[], physical_gpu=0, float32=True, TF32=False, AMP=False, no_automatic_retry=True,
        launch_instruction='Preparation only in Step2; real stage must be explicitly invoked later.')


def checked_pin(gate, ledger, key, item):
    with gate.operation(item['path'], 'hash'):
        require(ledger.call(key, pin, item['path']) == {k: item[k] for k in ['path', 'sha256']}, 'payload provenance differs')


def save_checkpoint(path, value, gate, ledger, key):
    import torch
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.exists(), 'checkpoint overwrite forbidden')
    with gate.operation(path, 'write'):
        ledger.call(key, torch.save, cpu_copy(value), path)
    with gate.operation(path, 'hash'):return pin(path)


def load_checkpoint(item, gate):
    import torch
    with gate.operation(item['path'], 'hash'):require(pin(item['path']) == item, 'new checkpoint hash differs')
    with gate.operation(item['path'], 'load'):return torch.load(item['path'], map_location='cpu', weights_only=True)


def json_hash(value):
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def claim_stage(cfg, stage, binding):
    require(stage in ['train', 'eval'], 'source stages only')
    item = dict(stage=stage, binding=binding, pid=os.getpid(), no_automatic_retry=True)
    path = Path(cfg['output']) / (stage + '-started.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    write_new(path, item)
    return item


def observation_summary(observation):
    # Primary implementation is deliberately separate from independent_summary.
    import hashlib
    import struct
    require(set(observation) == set(SHAPES), 'only four public observation fields')
    whole = hashlib.sha256(); parts = {}
    for name in sorted(SHAPES):
        a = np.asarray(observation[name])
        require(a.shape == SHAPES[name] and a.dtype == (np.uint8 if name.endswith('rgb') else np.float32)
            and np.isfinite(a).all(), 'public observation schema differs')
        h = hashlib.sha256()
        for block in [name.encode(), str(a.dtype).encode(), struct.pack('=' + 'q' * a.ndim, *a.shape), a.tobytes(order='C')]:
            whole.update(block); h.update(block)
        parts[name] = h.hexdigest()
    return dict(observation_sha256=whole.hexdigest(), component_sha256=parts)
