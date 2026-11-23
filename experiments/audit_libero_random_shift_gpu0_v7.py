"""Fresh-process independent v7 archive audit with GPU0 revision provenance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments import libero_random_shift_gpu0_evaluation_v7 as p
from experiments import audit_libero_random_shift_v7 as original


def audit(config, binding, stage):
    cfg, manifest, _ = p.preflight(config, binding, stage)
    base = Path(cfg['output']) / stage
    try:
        result = json.loads((base / 'result.json').read_text())
        execution = json.loads((base / 'execution.json').read_text())
        p.require(execution == dict(config=p.pin(config), binding=p.pin(binding), original_science=manifest['original_science'],
            training_completion=manifest['training_completion'], result=p.pin(base / 'result.json'),
            gpu=execution['gpu'], physical_gpu=0, GPU_UUID=manifest['GPU_UUID'],
            numerical=dict(float32=True, AMP=False, TF32=False, deterministic=True, cpu_threads=1, interop_threads=1)),
            'GPU0 evaluation execution provenance differs')
        gpu = execution['gpu']['target_gpu']
        p.require(gpu[0] == '0' and gpu[1] == manifest['GPU_UUID'] and int(gpu[3]) <= 512 and int(gpu[4]) <= 5
            and not any(manifest['GPU_UUID'] in line for line in execution['gpu']['compute_processes_before_run'].splitlines()),
            'GPU0 resource admission differs')
        training = json.loads(Path(manifest['training']['path']).read_text())
        proof = original.audit_evaluation(cfg, stage, result, source_loader=original.independent_prefix, training=training)
        proof.update(config=p.pin(config), binding=p.pin(binding), result=p.pin(base / 'result.json'),
            original_science=manifest['original_science'], training_completion=manifest['training_completion'])
        p.write_new(base / 'independent-audit.json', proof)
        p.write_new(base / 'completion.json', dict(status='complete_audited_postgrasp_' + stage,
            audit=p.pin(base / 'independent-audit.json'), result=p.pin(base / 'result.json'), decision=proof['decision']))
        return {k: v for k, v in proof.items() if k not in ['actual']}
    except BaseException as error:
        p.write_new(base / 'audit-failure.json', dict(status='technical_gpu0_evaluation_audit_failure', error=repr(error)))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--binding', type=Path, required=True)
    parser.add_argument('--stage', choices=['handoff', 'full'], required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config, args.binding, args.stage)))
