"""Opt-in shared3A SPT adapter; legacy frozen implementations stay unchanged."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch

from src.algorithms.libero_spatial_readout_policy_v3 import VisualReadoutPolicyV3, make_visual_readout_policy_v3
from src.skills.libero_pick_place_spt import (
    LearnableLiberoPickPlaceSPT, build_libero_pick_place_spt, instantiate_libero_pick_place_spi,
)

ARMS = ('A_original', 'B_fomaml', 'C_pooled_bc')
SOURCE_TASKS = (0, 1, 3, 4, 7)
POLICY_PARAMETERS = 1499144
CONTEXT_PARAMETERS = 19789
GENERATOR_PARAMETERS = POLICY_PARAMETERS + CONTEXT_PARAMETERS
VERSION = 'v3-shared3a-source-abc-v1'


def trainable_named(module):
    result = tuple((name, value) for name, value in module.named_parameters() if value.requires_grad)
    if not result:
        raise ValueError('nonempty trainable parameter route required')
    return result


def validate_policy(policy):
    if not isinstance(policy, VisualReadoutPolicyV3) or policy.readout_arm != 'spatial_coordinates_zero_xyz':
        raise ValueError('fixed shared3A v3 policy required')
    if policy.window != 1 or policy.fusion[0].in_features != 268:
        raise ValueError('frame-only zeroXYZ268 contract differs')
    allowed = ('visual_encoder.projection.', 'fusion.', 'recurrent.', 'action_head.')
    route = trainable_named(policy)
    if sum(p.numel() for _, p in route) != POLICY_PARAMETERS or any(not n.startswith(allowed) for n, _ in route):
        raise ValueError('v3 trainable parameter route differs')
    backbone = policy.visual_encoder.backbone
    if backbone.training or any(p.requires_grad or p.grad is not None for p in backbone.parameters()):
        raise ValueError('frozen backbone/BN contract violated')
    projection = policy.visual_encoder.projection
    if projection.spatial.temperature.requires_grad or float(projection.spatial.temperature) != 1.:
        raise ValueError('frozen temperature contract violated')
    if any(v.requires_grad for v in policy.buffers()):
        raise ValueError('policy buffers must not require gradients')
    return route


def v3_learning_config(learning):
    result = deepcopy(learning)
    result['policy']['memory_mode'] = 'cnn_only'
    result['policy']['policy_family'] = 'frozen_resnet18_shared3a_frame_mlp_v3'
    return result


def build_v3_spt(family, learning):
    record = build_libero_pick_place_spt(family, v3_learning_config(learning))
    if record.static_schema['context_dimension'] != 11:
        raise ValueError('structured context11 required')
    return replace(record, version=VERSION,
        static_schema={**deepcopy(record.static_schema), 'policy_backend': 'shared3a_v3_zero_xyz',
            'trainable_policy_parameters': POLICY_PARAMETERS},
        omega={**deepcopy(record.omega), 'status': 'untrained_v3_reference',
            'trainable_generator_parameters': GENERATOR_PARAMETERS})


def instantiate_v3_spi(record, family, learning, task_id):
    if type(task_id) is not int or task_id not in SOURCE_TASKS:
        raise PermissionError('this scientific phase admits source tasks only')
    return instantiate_libero_pick_place_spi(record, family, v3_learning_config(learning), task_id)


class LearnableLiberoPickPlaceSPTV3(LearnableLiberoPickPlaceSPT):
    """Shared trainable initialization plus the original context action residual."""
    def __init__(self, record, template, *, arm):
        if arm not in ARMS or record.version != VERSION:
            raise ValueError('explicit v3 arm and SPT version required')
        validate_policy(template)
        with torch.random.fork_rng(devices=[]):
            super().__init__(record, template)
        self.context_to_action_head.to(device=template.action_head.weight.device, dtype=template.action_head.weight.dtype)
        self.arm = arm
        self.generator_route()

    def _context(self, spi):
        task = spi.parameter_binding.get('task_id')
        if type(task) is not int or task not in SOURCE_TASKS:
            raise PermissionError('validation/held-out SPI denied in source phase')
        return super()._context(spi)

    def generator_route(self):
        validate_policy(self.template)
        route = trainable_named(self)
        if self.context_to_action_head.in_features != 11 or sum(p.numel() for p in self.context_to_action_head.parameters()) != CONTEXT_PARAMETERS:
            raise ValueError('context generator capacity differs')
        if sum(p.numel() for _, p in route) != GENERATOR_PARAMETERS:
            raise ValueError('trainable generator route differs')
        return route

    def instantiate(self, spi):
        self.generator_route()
        instance = super().instantiate(spi)
        instance.policy._entropy_views = None
        instance.policy._completed_forward = False
        instance.policy.visual_encoder.projection._last_entropy = None
        validate_policy(instance.policy)
        return instance


def make_v3_abc_generators(record, policy_config, *, seed, public_state=None):
    """No file loads/downloads: public weights must already be admitted in memory."""
    model = make_visual_readout_policy_v3(policy_config, arm='spatial_coordinates_zero_xyz', seed=seed, public_state=public_state)
    original = LearnableLiberoPickPlaceSPTV3(record, model, arm=ARMS[0])
    result = {ARMS[0]: original}
    for arm in ARMS[1:]:
        candidate = original.clone_candidate()
        candidate.arm = arm
        result[arm] = candidate
    return result
