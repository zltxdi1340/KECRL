"""Future explicit360 evaluation of audited no-query training; never auto-run."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import torch

from experiments import libero_v3_source_abc_training_v2 as e
from experiments.run_libero_v3_source_abc import eval_core, real_profile


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args(); cfg, _ = e.preflight(args.binding, 'eval')
    device, gpu = e.runtime(cfg); ledger = e.BudgetLedger(cfg, 'eval'); gate = e.PayloadGate()
    e.claim_stage(cfg, 'eval', e.pin(args.binding))
    inputs = e.base.declared_inputs(cfg)
    training = json.loads((Path(cfg['output']) / 'train/training.json').read_text())
    from src.environments.libero_initial_state_reader import load_initial_state_rows, inspect_initial_bank_header
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    def initial(task):
        item = inputs['initial_banks'][str(task)]
        with gate.operation(item['path'], 'load'):
            header = inspect_initial_bank_header(item['path'], item)
            return load_initial_state_rows(item['path'], {**item, 'pickle_header_sha256': header['pickle_header_sha256']},
                list(range(20)), authorized_indices=list(range(20)))
    def adapter(task, states):
        return _build_injected_adapter(suite_name='libero_spatial', task_id=task, seed=20261022, image_size=128,
            max_episode_steps=300, stabilization_steps=5, initial_states=states)
    with gate.installed():
        result = eval_core(cfg, training, real_profile(cfg), None, gate=gate, ledger=ledger, device=device,
            initial_loader=initial, adapter_factory=adapter)
    e.write_new(Path(cfg['output']) / 'eval/process.json', dict(config=e.pin(e.CONFIG), binding=e.pin(args.binding),
        contract=e.pin(e.CONTRACT), GPU=gpu, pid=os.getpid(), ledger=result['ledger'], device=str(device),
        dtype='float32', deterministic=torch.are_deterministic_algorithms_enabled(),
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        matmul_TF32=torch.backends.cuda.matmul.allow_tf32, cudnn_TF32=torch.backends.cudnn.allow_tf32,
        CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'], episodes=len(result['rows']))))


if __name__ == '__main__':main()
