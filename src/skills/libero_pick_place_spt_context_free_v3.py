"""Opt-in constant-generator SPT ablation on the immutable shared3A policy."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import torch
from torch import nn

from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
from src.skills.libero_pick_place_spt import LiberoPickPlacePolicyInstance
from src.skills.libero_pick_place_spt_v3 import (
    build_v3_spt, instantiate_v3_spi, validate_policy, POLICY_PARAMETERS, SOURCE_TASKS,
)

ARMS = ('A_original', 'B_fomaml_context_free', 'C_pooled_bc_context_free')
VERSION = 'v3-shared3a-context-free-source-abc-v1'
CONTEXT_PARAMETERS = 0
GENERATOR_PARAMETERS = POLICY_PARAMETERS


def build_context_free_spt(family, learning):
    record = build_v3_spt(family, learning)
    return replace(record, version=VERSION,
        static_schema={**deepcopy(record.static_schema), 'generator': 'constant_policy_initialization',
            'generator_context_dimension': 0, 'SPI_context_role': 'metadata_only_not_read_by_generator'},
        omega={**deepcopy(record.omega), 'status': 'untrained_constant_generator_ablation',
            'context_dimension': 0, 'trainable_generator_parameters': GENERATOR_PARAMETERS})


class ContextFreeLiberoSPT(nn.Module):
    """G_omega(z)=omega; only the shared policy owns trainable parameters."""
    def __init__(self, record, template, *, arm):
        super().__init__()
        if record.version != VERSION or arm not in ARMS:
            raise ValueError('explicit constant-generator version and arm required')
        validate_policy(template)
        self.record, self.template, self.arm = record, template, arm
        self.generator_route()

    def validate_spi(self, spi):
        task = spi.parameter_binding.get('task_id')
        if type(task) is not int or task not in SOURCE_TASKS:
            raise PermissionError('source SPI only; validation/held-out remain sealed')
        if (spi.spt_id, spi.spt_version, spi.skill_family) != (
            self.record.spt_id, self.record.version, self.record.skill_family):
            raise ValueError('SPI does not reference this SPT version/family')
        # initialization_state/context is deliberately never consulted.
        return task

    def generator_route(self):
        policy_route = validate_policy(self.template)
        route = tuple((name, p) for name, p in self.named_parameters() if p.requires_grad)
        if (tuple(name for name, _ in route) != tuple('template.'+name for name, _ in policy_route)
            or sum(p.numel() for _, p in route) != POLICY_PARAMETERS):
            raise ValueError('constant generator must contain exactly the policy route')
        return route

    def instantiate(self, spi):
        self.validate_spi(spi); self.generator_route()
        policy = deepcopy(self.template)
        policy._entropy_views = None; policy._completed_forward = False
        policy.visual_encoder.projection._last_entropy = None
        policy.recurrent.flatten_parameters(); validate_policy(policy)
        return LiberoPickPlacePolicyInstance(spi, torch.empty(0, device=policy.action_head.weight.device), policy)

    def clone_candidate(self):
        return deepcopy(self)


def make_context_free_abc(record, policy_config, *, seed, public_state=None):
    """Blank or already-admitted public weights only; no IO/downloads."""
    model = make_visual_readout_policy_v3(policy_config, arm='spatial_coordinates_zero_xyz',
        seed=seed, public_state=public_state)
    original = ContextFreeLiberoSPT(record, model, arm=ARMS[0])
    result = {ARMS[0]: original}
    for arm in ARMS[1:]:
        candidate = original.clone_candidate(); candidate.arm = arm; result[arm] = candidate
    return result


instantiate_context_free_spi = instantiate_v3_spi
