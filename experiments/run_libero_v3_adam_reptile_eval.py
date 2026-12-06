"""Run the validated four-arm rollout engine on this experiment's lineage."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace

from experiments import libero_v3_adam_reptile_execution as train
from experiments import libero_v3_adam_reptile_freeze as freeze
from experiments import libero_v3_adam_reptile_protocol as p
from experiments import libero_v3_inner_horizon_evaluation as previous
from experiments import run_libero_v3_inner_horizon_eval as engine
from experiments.libero_v3_inner_horizon_gpu1_evaluation_v2 import egl_identity
from experiments.run_libero_v3_adam_reptile import real_profile
from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
from src.environments.libero_initial_state_reader import inspect_initial_bank_header, load_initial_state_rows

STATUS = 'complete_adam_reptile_source480_pending_independent_audit'
AUDIT_STATUS = 'passed_independent_adam_reptile_source480_audit'


def rollout_decision(rows):
    keys = ('probe_task', 'seed', 'arm', 'initial_state_index', 'episode_id', 'success')
    return p.decision([{key: row[key] for key in keys} for row in rows])


def isolated_contract():
    values = dict(vars(previous))
    values.update(SEEDS=p.SEEDS, ARMS=p.ARMS, jobs=p.jobs, decision=rollout_decision,
                  STATUS=STATUS, AUDIT_STATUS=AUDIT_STATUS)
    return SimpleNamespace(**values)


def reuse_core(implementation, **namespace):
    """Supply this version's explicit contract without mutating old modules."""
    values = {**implementation.__globals__, 'e': isolated_contract(), **namespace}
    return FunctionType(implementation.__code__, values, implementation.__name__,
                        implementation.__defaults__, implementation.__closure__)


class PayloadGate(previous.base.PayloadGate):
    def __init__(self, cfg, lineage, *, audit=False):
        super().__init__()
        p.require(lineage['jobs'] == p.jobs() and set(cfg['initial_banks']) == {'0', '1'},
                  'frozen source jobs and initial banks')
        p.require([tuple(r[k] for k in ('probe', 'seed', 'arm')) for r in lineage['targets']]
                  == train.identities('target'), 'exact 24 target endpoints')
        self.allowed = {}
        for row in lineage['targets']:
            path = Path(row['checkpoint']['path'])
            p.require(path == train.checkpoint_path(cfg, 'target', tuple(row[k] for k in ('probe', 'seed', 'arm'))),
                      'target path outside experiment')
            self.allowed[str(path.resolve())] = {'hash', 'load'}
        if not audit:
            for pin in cfg['initial_banks'].values():
                self.allowed[str(Path(pin['path']).resolve())] = {'load'}
        for job in lineage['jobs']:
            path = Path(cfg['output'])/'eval'/(job['episode_id']+'.npz')
            self.allowed[str(path.resolve())] = {'hash', 'load'} if audit else {'write', 'hash'}

    def operation(self, path, kind):
        p.require(kind in self.allowed.get(str(Path(path).resolve()), set()), 'payload outside bound eval scope')
        return super().operation(path, kind)


def egl_preflight(cfg):
    index = cfg['runtime']['MUJOCO_EGL_DEVICE_ID']
    p.require(os.environ.get('MUJOCO_EGL_DEVICE_ID') == index, 'EGL environment differs from binding')
    receipt = egl_identity(int(index))
    p.require(receipt['GPU_UUID'] == cfg['runtime']['GPU_UUID'], 'physical GPU0 and EGL UUID differ')
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--binding', type=Path, required=True)
    args = parser.parse_args()
    cfg, bound = freeze.validate(args.binding, 'eval')
    train.check_deadline()
    egl = egl_preflight(cfg)
    device, gpu = train.previous.runtime(cfg)
    # Real driver imports and UUID must agree before a claim or any payload read.
    import robosuite
    from robosuite.utils import binding_utils

    p.require(binding_utils.GLContext.__module__ == 'robosuite.renderers.context.egl_context',
              'real robosuite EGL import route differs')
    root = Path(cfg['output'])
    root.mkdir(parents=True, exist_ok=False)
    train.previous.fsync_directory(root.parent)
    claim = dict(stage='eval', binding=freeze.pin(args.binding), pid=os.getpid(),
                 no_automatic_retry=True, GPU=gpu, EGL=egl, robosuite_version=robosuite.__version__)
    train.previous.durable_json(root/'eval-started.json', claim)
    lineage = bound['lineage']
    gate, ledger = PayloadGate(cfg, lineage), previous.BudgetLedger(cfg)

    def initial(task):
        item = cfg['initial_banks'][str(task)]
        with gate.operation(item['path'], 'load'):
            header = inspect_initial_bank_header(item['path'], item)
            return load_initial_state_rows(item['path'],
                {**item, 'pickle_header_sha256': header['pickle_header_sha256']},
                list(range(20)), authorized_indices=list(range(20)))

    def adapter(task, states):
        return _build_injected_adapter(suite_name='libero_spatial', task_id=task, seed=20261022,
            image_size=128, max_episode_steps=300, stabilization_steps=5, initial_states=states)

    with gate.installed():
        result = reuse_core(engine.run_core)(cfg, lineage, real_profile(cfg), gate=gate,
            ledger=ledger, device=device, initial_loader=initial, adapter_factory=adapter)
    train.previous.durable_json(root/'eval/process.json', {**claim, 'ledger': result['ledger'],
        'evaluation': freeze.pin(root/'eval/evaluation.json')})
    print(json.dumps(dict(status=result['status'], episodes=len(result['rows']))), flush=True)


if __name__ == '__main__':
    main()
