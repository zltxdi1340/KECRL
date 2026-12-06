"""Phase-specific access and compute admission for Adam-Reptile."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date
from pathlib import Path

from experiments import libero_v3_adam_reptile_protocol as p
from experiments import libero_v3_inner_horizon_execution as previous
from experiments.libero_formal_execution import Ledger

base = previous.base
require, pin = p.require, previous.pin
TRAIN_STATUS = 'complete_adam_reptile_training_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_adam_reptile_training_audit'
PROFILE = 'fixed_v3_adam_reptile'
AUDIT_OUTPUT = 'independent-audit.json'


def check_deadline():
    require(date.today().isoformat() <= p.DEADLINE, 'Adam-Reptile source deadline expired')


def caps(cfg):
    b = p.budget()
    cache = cfg['cache_budget']
    return dict(source_outer=b['source_outer'], source_bc_outer=b['source_bc_outer'],
                source_reptile_outer=b['source_reptile_outer'], source_backward=b['source_data_gradients'],
                source_forward=b['source_data_gradients'], source_inner=b['source_temporary_adam'],
                target_updates=b['target_updates'], target_forward=b['target_updates'],
                target_backward=b['target_updates'], spatial_readout=b['train_policy_forwards'] * 2,
                source_checkpoints=18, target_checkpoints=24, window_cache=18, source_sha=10,
                cache_encoder=cache['frozen_encoder_calls_max'],
                cache_image_rows=cache['frozen_encoder_image_rows_max'],
                dataset_items=cache['dataset_items_max'], hdf5_slices=cache['hdf5_slices_max'],
                hdf5_opens=36, public_sha=1, public_load=1, initial_reads=0, native_steps=0,
                sealed_role_reads=0, generator_vjp=0)


class BudgetLedger(base.legacy.BudgetLedger):
    def __init__(self, cfg):
        self.cfg = cfg
        Ledger.__init__(self, caps(cfg), seconds=cfg['runtime']['training_and_cache_wall_seconds_max'])


def ledger(cfg):
    return BudgetLedger(cfg)


def identities(kind):
    return [(probe, seed, arm) for probe in p.PROBES for seed in p.SEEDS
            for arm in (p.ARMS[1:] if kind == 'source' else p.ARMS)]


def checkpoint_path(cfg, kind, identity):
    probe, seed, arm = identity
    return Path(cfg['checkpoints']) / f'{kind}-{probe}-{seed}-{arm}-last{200 if kind == "source" else 500}.pt'


class FoldAccess:
    def __init__(self, probe, events):
        require(probe in p.PROBES, 'unknown probe')
        self.probe, self.events = probe, events
        self.sources, self.targets, self.reads = set(), set(), set()

    def admit(self, task, role):
        allowed = (task in p.SOURCES and type(task) is int
                   and ((not self.targets and task != self.probe and role in ('meta_support', 'meta_query')
                         and (self.probe, 'meta_support') not in self.reads)
                        or (task == self.probe and role == 'meta_support' and len(self.sources) == 9)))
        if not allowed or (task, role) in self.reads:
            raise PermissionError('sealed role, repeated cache or closed fold barrier')
        self.reads.add((task, role))
        self.events.append(dict(event='cache', probe=self.probe, task=task, role=role))

    def complete(self, kind, seed, arm):
        destination = self.sources if kind == 'source' else self.targets
        require((self.probe, seed, arm) in identities(kind) and (seed, arm) not in destination,
                'invalid or duplicate endpoint')
        require((kind == 'source') != ((self.probe, 'meta_support') in self.reads),
                'endpoint outside admitted fold phase')
        destination.add((seed, arm))
        self.events.append(dict(event=kind, probe=self.probe, seed=seed, arm=arm))


class PayloadGate(base.PayloadGate):
    def __init__(self, cfg, inputs, *, audit=False):
        base.legacy.PayloadGate.__init__(self)
        self.audit, self.cache = audit, None
        require(set(inputs['sources']) == {str(t) for t in p.SOURCES}, 'source input roster')
        self.sources = {str(Path(item['path']).resolve()): int(task) for task, item in inputs['sources'].items()}
        self.allowed = {str(Path(inputs['public_weights']['path']).resolve()): {'hash', 'load'}}
        for kind in ('source', 'target'):
            for identity in identities(kind):
                path = str(checkpoint_path(cfg, kind, identity).resolve())
                self.allowed[path] = {'hash', 'load'} if audit else {'write', 'hash'}


@contextmanager
def observed_training(ledger):
    """Count actual loss forwards, spatial readouts and reverse data gradients."""
    from unittest.mock import patch
    import torch
    from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as bc
    from src.algorithms import libero_bc_adam_reptile_v1 as learning
    from src.algorithms.libero_spatial_readout_policy_v3 import SpatialCoordinateReadout

    mode = {'phase': None}
    original_bc, original_adam = bc.bc_loss_v3, learning.bc_loss_v3
    reverse, backward = torch.autograd.grad, torch.Tensor.backward
    readout = SpatialCoordinateReadout.forward

    def loss(fn):
        def call(*args, **kwargs):
            return ledger.call(mode['phase'] + '_forward', fn, *args, **kwargs)
        return call

    def gradient(*args, **kwargs):
        require(mode['phase'] == 'source', 'source gradients outside source phase')
        return ledger.call('source_backward', reverse, *args, **kwargs)

    def tensor_backward(*args, **kwargs):
        return ledger.call(mode['phase'] + '_backward', backward, *args, **kwargs)

    def read(*args, **kwargs):
        return ledger.call('spatial_readout', readout, *args, **kwargs)

    with patch.object(bc, 'bc_loss_v3', loss(original_bc)), patch.object(learning, 'bc_loss_v3', loss(original_adam)), \
         patch.object(torch.autograd, 'grad', gradient), patch.object(torch.Tensor, 'backward', tensor_backward), \
         patch.object(SpatialCoordinateReadout, 'forward', read):
        yield mode
