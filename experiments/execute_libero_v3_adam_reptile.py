"""Once-only stage launch, followed by a fresh independent CPU audit."""
import argparse
import json
import os
from pathlib import Path
import sys

from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_freeze as freeze
from experiments import libero_v3_adam_reptile_protocol as p
from experiments.libero_process_watchdog_v2 import launch
from experiments.libero_v3_inner_horizon_gpu1_evaluation_v2 import egl_identity
from experiments.run_libero_source_internal_spt_spi_diagnostic_v2 import idle_gpu


def execute(phase, binding):
    cfg, _ = freeze.validate(binding, phase)
    e.check_deadline()
    gpu = idle_gpu(0)
    runtime = cfg['runtime']
    p.require(gpu['target_gpu'][1] == runtime['GPU_UUID'], 'GPU0 UUID mismatch; no device switch')
    if phase == 'eval':
        egl = egl_identity(int(runtime['MUJOCO_EGL_DEVICE_ID']))
        p.require(egl['GPU_UUID'] == runtime['GPU_UUID'], 'EGL UUID does not match physical GPU0')
    p.require(not Path(cfg['output']).exists(), 'exclusive real-run path required')
    log = freeze.VALIDATION/f'{phase}-real'
    log.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, **{k: runtime[k] for k in ('CUDA_VISIBLE_DEVICES', 'MUJOCO_EGL_DEVICE_ID', 'MUJOCO_GL')},
           'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'OPENBLAS_NUM_THREADS': '1', 'PYTHONHASHSEED': '0'}
    suffix = '' if phase == 'train' else '_eval'
    cap = 'training_and_cache_wall_seconds_max' if phase == 'train' else 'closed_loop_wall_seconds_max'
    processes = []
    try:
        for prefix, label, cpu, seconds in [('run', 'primary', False, runtime[cap]),
                                             ('audit', 'audit', True, 1800)]:
            module = f'experiments.{prefix}_libero_v3_adam_reptile{suffix}'
            processes.append(launch([sys.executable, '-m', module, '--binding', str(binding)],
                console=log/f'{label}.log', environment={**env, 'CUDA_VISIBLE_DEVICES': ''} if cpu else env,
                seconds=seconds, rss_limit=runtime['RSS_limit_bytes']))
    except BaseException as error:
        e.previous.durable_json(log/'stopped.json', dict(error=repr(error), processes=processes, automatic_retry=False))
        raise
    evidence = Path(cfg['output'])/phase/'independent-audit.json'
    result = dict(status='complete_independently_audited_adam_reptile_'+phase,
                  processes=processes, audit=freeze.pin(evidence), automatic_retry=False,
                  validation_authorized=False, heldout_authorized=False)
    e.previous.durable_json(log/'pipeline.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('train', 'eval'))
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(execute(args.phase, args.binding)), flush=True)
