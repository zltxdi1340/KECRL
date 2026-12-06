"""Original480 evaluation core with explicit GPU1 CUDA/EGL UUID admission."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from experiments import libero_v3_inner_horizon_gpu1_evaluation_v2 as e
from experiments.run_libero_v3_inner_horizon_eval import run_core
from experiments.run_libero_v3_inner_horizon import real_profile


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    cfg,lineage,_=e.preflight(args.binding);device,gpu=e.runtime(cfg)
    e.parent.claim(cfg,e.pin(args.binding))
    gate=e.parent.PayloadGate(cfg,lineage);ledger=e.parent.BudgetLedger(cfg)
    from src.environments.libero_initial_state_reader import inspect_initial_bank_header,load_initial_state_rows
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    def initial(task):
        item=cfg['initial_banks'][str(task)]
        with gate.operation(item['path'],'load'):
            header=inspect_initial_bank_header(item['path'],item)
            return load_initial_state_rows(item['path'],{**item,'pickle_header_sha256':header['pickle_header_sha256']},list(range(20)),authorized_indices=list(range(20)))
    def adapter(task,states):
        return _build_injected_adapter(suite_name='libero_spatial',task_id=task,seed=20261022,image_size=128,
            max_episode_steps=300,stabilization_steps=5,initial_states=states)
    with gate.installed():
        result=run_core(cfg,lineage,real_profile(cfg),gate=gate,ledger=ledger,device=device,initial_loader=initial,adapter_factory=adapter)
    e.durable_json(Path(cfg['output'])/'eval/process.json',dict(binding=e.pin(args.binding),config=e.pin(e.CONFIG),
        lineage=e.pin(e.parent.LINEAGE),contract=e.pin(e.CONTRACT),parent_evaluation_binding=e.pin(e.parent.BINDING),
        pid=os.getpid(),GPU=gpu,ledger=result['ledger'],device=str(device),dtype='float32',
        deterministic=torch.are_deterministic_algorithms_enabled(),torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),matmul_TF32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_TF32=torch.backends.cudnn.allow_tf32,CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'],episodes=len(result['rows']))),flush=True)


if __name__=='__main__':main()
