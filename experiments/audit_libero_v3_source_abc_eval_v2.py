"""Future fresh CPU audit of360 source episodes; no source/initial rereads."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import torch

from experiments import libero_v3_source_abc_training_v2 as e
from experiments.audit_libero_v3_source_abc import audit_evaluation


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args(); e.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'fresh CPU audit required')
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    cfg, _ = e.preflight(args.binding, 'eval'); base = Path(cfg['output']); root = base / 'eval'
    process_path = root / 'process.json'; process = json.loads(process_path.read_text())
    claim = json.loads((base / 'eval-started.json').read_text())
    e.require(claim == dict(stage='eval', binding=e.pin(args.binding), pid=process['pid'], no_automatic_retry=True), 'eval one-run claim')
    e.require(process['config'] == e.pin(e.CONFIG) and process['binding'] == e.pin(args.binding)
        and process['contract'] == e.pin(e.CONTRACT) and process['pid'] != os.getpid()
        and process['device'] == 'cuda:0' and process['dtype'] == 'float32' and process['deterministic'] is True
        and process['matmul_TF32'] is process['cudnn_TF32'] is False
        and process['torch_threads'] == process['interop_threads'] == 1
        and process['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
        and all(v == '1' for v in process['CPU_thread_environment'].values()), 'eval runtime differs')
    from experiments.libero_action_component_audit_execution import zero_update_guard
    raw_path = root / 'evaluation.json'; raw = json.loads(raw_path.read_text())
    training = json.loads((base / 'train/training.json').read_text()); gate = e.PayloadGate()
    with gate.installed(), zero_update_guard():
        report = audit_evaluation(cfg, raw, training, gate=gate, expected_profile='fixed_v3')
        journal = [json.loads(line) for line in (root / 'episodes.jsonl').read_text().splitlines()]
        e.require(journal == raw['rows'] and process['ledger'] == raw['ledger'], 'eval journal/process ledger differs')
    e.write_new(root / 'independent-audit.json', dict(**report, raw=e.pin(raw_path), primary_process=e.pin(process_path),
        binding=e.pin(args.binding), pid=os.getpid()))
    e.write_new(root / 'completion.json', dict(status='complete_independently_audited_v3_ABC_360_v2',
        evaluation=e.pin(raw_path), audit=e.pin(root / 'independent-audit.json'), decision=report['decision']))
    print(json.dumps(dict(status=report['status'], decision=report['decision'])))


if __name__ == '__main__':main()
