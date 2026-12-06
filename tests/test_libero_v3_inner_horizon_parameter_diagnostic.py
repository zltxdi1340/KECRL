"""Checks for the read-only endpoint and partial SGD geometry formulas."""
import math

import pytest
import torch

from experiments import analyze_libero_v3_inner_horizon_parameters as analysis


def test_endpoint_distances_include_each_admitted_weight_and_bias():
    before = {'weight': torch.tensor([3., 0.]), 'bias': torch.tensor([4.])}
    after = {'weight': torch.tensor([0., 3.]), 'bias': torch.tensor([4.])}
    metrics = analysis.tensor_comparison(before, after, ['weight', 'bias'])
    assert metrics['coordinates'] == 3
    assert metrics['before_l2'] == metrics['after_l2'] == 5.
    assert metrics['delta_l2'] == pytest.approx(math.sqrt(18))
    assert metrics['delta_rms'] == pytest.approx(math.sqrt(6))
    assert metrics['cosine'] == pytest.approx(16/25)


def test_zero_norm_does_not_create_cosine_or_relative_delta():
    metrics = analysis.tensor_comparison({'w': torch.zeros(2)}, {'w': torch.ones(2)}, ['w'])
    assert metrics['cosine'] is metrics['delta_over_before'] is metrics['norm_ratio'] is None


def test_step_lengths_do_not_identify_net_displacement():
    # Two gradients of equal norm can perfectly cancel or add in phase.
    assert analysis.sgd_path_bounds([.001, .001]) == pytest.approx((0., .002))
    assert analysis.sgd_path_bounds([.001]) == pytest.approx((.001, .001))
    assert analysis.sgd_path_bounds([.002, .001, .0005]) == pytest.approx((.0005, .0035))


@pytest.mark.parametrize('lengths', [[], [-1.], [float('nan')], [float('inf')]])
def test_invalid_step_magnitudes_are_rejected(lengths):
    with pytest.raises(ValueError):
        analysis.sgd_path_bounds(lengths)


def test_sgd_step_magnitude_applies_clip_and_does_not_claim_post_step_loss():
    inner = [dict(index=0, support_gradient_norm=2., clip_scale=.499, clipped=True, support_loss=.05),
             dict(index=1, support_gradient_norm=.5, clip_scale=1., clipped=False, support_loss=.04)]
    lengths, clipped, first, before_last = analysis.read_inner_steps(dict(inner=inner, support_minibatch_reused=True), 2, .001)
    assert lengths == pytest.approx([.000998, .0005])
    assert clipped == 1 and (first, before_last) == (.05, .04)


def test_metadata_mismatch_refuses_before_json_decode(tmp_path):
    path = tmp_path / 'meta.json'
    path.write_text('malformed JSON')
    with pytest.raises(ValueError, match='metadata SHA differs'):
        analysis.read_pinned_json(path.resolve(), analysis.sha_reference(path.resolve(), '0'*64))


def test_readonly_compute_blocks_forward_grad_and_optimizer():
    blank = torch.nn.Linear(2, 1)
    with analysis.readonly_compute():
        with pytest.raises(PermissionError):
            blank(torch.zeros(1, 2))
        with pytest.raises(PermissionError):
            torch.optim.Adam(blank.parameters())
        with pytest.raises(PermissionError):
            torch.autograd.grad(blank.weight, blank.bias)
