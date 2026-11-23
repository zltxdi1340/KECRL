"""Run the original v7 handoff algorithm on explicitly versioned physical GPU0."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

import numpy as np

from experiments import libero_random_shift_gpu0_evaluation_v7 as p
from experiments import run_libero_random_shift_v7 as original
from experiments.run_libero_eef_xyz_control import check_runtime
from experiments.run_libero_pretrained_vision_control import tensor_hash


def runtime(manifest):
    import torch
    from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu
    gpu = idle_gpu(0)
    p.require(gpu['target_gpu'][1] == manifest['GPU_UUID'], 'frozen GPU0 UUID differs')
    p.require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'one pinned GPU0 required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device('cuda:0'), gpu


def evaluate(config, binding, stage):
    import torch
    from src.environments.libero_initial_state_reader import load_initial_state_rows
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    cfg, manifest, _ = p.preflight(config, binding, stage)
    check_runtime(cfg, stage)
    device, gpu = runtime(manifest)
    training = json.loads(Path(manifest['training']['path']).read_text())
    endpoints = {(r['seed'], r['controller']): r for r in training['models']}

    def loader(seed, arm, ledger):
        endpoint = endpoints[seed, arm]
        item = endpoint['checkpoint']
        p.require(ledger.call('checkpoint_sha', p.pin, item['path']) == {k: item[k] for k in ['path', 'sha256']}, 'original checkpoint changed')
        state = ledger.call('checkpoint_load', torch.load, item['path'], map_location='cpu', weights_only=True)
        model = ledger.call('model_create', p.parent.make_policy, cfg['policy'], arm=arm, seed=seed)
        model.load_state_dict(state['state_dict'], strict=True)
        model.to(device).eval().requires_grad_(False)
        model.compute_guard = ledger.call
        return model

    def weights(model, seed, arm):
        digest = tensor_hash(model.state_dict())
        p.require(digest == endpoints[seed, arm]['checkpoint']['weight_hash']
            and all(not v.requires_grad and v.grad is None for v in model.parameters()), 'controller weights changed')
        return dict(seed=seed, controller=arm, weight_hash=digest)

    def predictor(model, obs, context, ledger):
        image = lambda key: torch.from_numpy(np.ascontiguousarray(obs[key])).permute(2, 0, 1).unsqueeze(0).to(device)
        prop = lambda key: torch.from_numpy(np.ascontiguousarray(obs[key])).unsqueeze(0).to(device)
        rows = min(model.window, 1 + (0 if context is None else context.shape[1]))
        ledger.begin('temporal_rows', rows)
        with torch.inference_mode():
            output, new_context, actual = model.forward_window_step(image('agentview_rgb'), image('eye_in_hand_rgb'),
                prop('joint_states'), prop('gripper_states'), context)
        p.require(actual == rows, 'bounded history row count differs')
        ledger.finish('temporal_rows', rows)
        ledger.last_prediction_entropy = ledger.call('entropy_evaluation_summaries', model.entropy_summary)
        return output[0].cpu().numpy().copy(), new_context

    def initial(ledger):
        indices = list(range(19 if stage == 'handoff' else 20))
        item = cfg['initial_bank']
        def decoded(kind, rows):
            (ledger.begin if kind == 'attempted' else ledger.finish)('numeric_rows', len(rows))
        return ledger.call('initial_row_loads', load_initial_state_rows, item['path'], item, indices,
            authorized_indices=indices, on_decode=decoded)

    def adapter(states):
        random.seed(20261022)
        np.random.seed(20261022)
        torch.manual_seed(20261022)
        return _build_injected_adapter(suite_name='libero_spatial', task_id=7, seed=20261022, image_size=128,
            max_episode_steps=300, stabilization_steps=5, initial_states=states)

    base = Path(cfg['output']) / stage
    result = original.evaluate_dataset(cfg, stage, model_loader=loader, initial_loader=initial,
        adapter_factory=adapter, predictor=predictor, weight_checker=weights, source_loader=original.load_prefix, destination=base)
    p.write_new(base / 'execution.json', dict(config=p.pin(config), binding=p.pin(binding),
        original_science=manifest['original_science'], training_completion=manifest['training_completion'],
        result=p.pin(base / 'result.json'), gpu=gpu, physical_gpu=0, GPU_UUID=manifest['GPU_UUID'],
        numerical=dict(float32=True, AMP=False, TF32=False, deterministic=True, cpu_threads=1, interop_threads=1)))
    return dict(status=result['status'], decision=result['decision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--stage', choices=['handoff', 'full'], required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.config, args.binding, args.stage)))
