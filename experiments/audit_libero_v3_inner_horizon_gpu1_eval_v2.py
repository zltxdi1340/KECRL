"""Fresh CPU480 audit with independent physical GPU1 execution provenance."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from experiments import libero_v3_inner_horizon_gpu1_evaluation_v2 as e
from experiments.audit_libero_v3_inner_horizon_eval import audit_core
from experiments.libero_action_component_audit_execution import zero_update_guard


def verify_process(process,binding):
    e.check_gpu_receipt(process['GPU'])
    e.require(process['pid']!=os.getpid() and process['binding']==e.pin(binding) and process['config']==e.pin(e.CONFIG)
        and process['lineage']==e.pin(e.parent.LINEAGE) and process['contract']==e.pin(e.CONTRACT)
        and process['parent_evaluation_binding']==e.pin(e.parent.BINDING) and process['device']=='cuda:0'
        and process['dtype']=='float32' and process['deterministic'] is True
        and process['matmul_TF32'] is process['cudnn_TF32'] is False
        and process['torch_threads']==process['interop_threads']==1 and process['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
        and process['CPU_thread_environment']=={k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}, 'GPU1 bound runtime differs')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    e.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='', 'fresh CPU audit only')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg,lineage,_=e.preflight(args.binding);root=Path(cfg['output']);output=root/'eval'
    e.durable_json(root/'audit-started.json',dict(pid=os.getpid(),binding=e.pin(args.binding),no_retry=True))
    try:
        process_path=output/'process.json';process=json.loads(process_path.read_text())
        claim=json.loads((root/'eval-started.json').read_text())
        e.require(claim==dict(stage='inner_horizon480_eval',binding=e.pin(args.binding),pid=process['pid'],no_automatic_retry=True),'single bound GPU1 evaluation')
        verify_process(process,args.binding)
        raw_path=output/'evaluation.json';raw=json.loads(raw_path.read_text())
        journal=[json.loads(s) for s in (output/'episodes.jsonl').read_text().splitlines()]
        progress=json.loads((output/'progress.json').read_text())
        e.require(journal==raw['rows'] and process['ledger']==raw['ledger'],'durable journal/process ledger')
        e.require(progress['completed_episodes']==480 and progress['pending_episode'] is None
            and progress['reserved_in_flight_native_steps']==0 and progress['completed_ledger']['counts']==raw['ledger']['counts'],'complete durable ledger')
        gate=e.parent.PayloadGate(cfg,lineage,audit=True)
        with gate.installed(),zero_update_guard(),torch.no_grad():
            report=audit_core(cfg,lineage,raw,gate=gate,expected_profile='fixed_inner_horizon_v3')
        e.durable_json(output/'independent-audit.json',dict(**report,raw=e.pin(raw_path),process=e.pin(process_path),
            binding=e.pin(args.binding),pid=os.getpid(),payload_events=gate.events))
        e.durable_json(output/'completion.json',dict(status=e.COMPLETE_STATUS,evaluation=e.pin(raw_path),
            audit=e.pin(output/'independent-audit.json'),decision=report['decision']))
        print(json.dumps(dict(status=report['status'],checks=report['checks'],decision=report['decision'])),flush=True)
    except BaseException as error:
        e.durable_json(output/'audit-stopped.json',dict(status='audit_rejected_no_retry',error=repr(error)));raise


if __name__=='__main__':main()
