"""Read-only audit revision for an enriched public-weight manifest record."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from experiments import audit_libero_v3_adam_reptile as original
from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_freeze as freeze
from experiments import libero_v3_adam_reptile_protocol as p
from experiments.libero_action_component_audit_execution import zero_update_guard

BINDING = p.ROOT/'configs/libero-v3-adam-reptile-train-audit-binding_v2.json'


def definition():
    cfg, original_binding = freeze.validate(freeze.BINDINGS['train'], 'train')
    root = Path(cfg['output'])/'train'
    log = freeze.VALIDATION/'train-real'
    process = json.loads((root/'process.json').read_text())
    claim = json.loads((root.parent/'train-started.json').read_text())
    stopped = json.loads((log/'stopped.json').read_text())
    train_pin = freeze.pin(freeze.BINDINGS['train'])
    p.require(claim == dict(stage='train', binding=train_pin, pid=process['pid'], no_automatic_retry=True)
              and process['binding'] == train_pin and process['training'] == freeze.pin(root/'training.json')
              and len(stopped['processes']) == 1 and stopped['processes'][0]['pid'] == process['pid']
              and stopped['processes'][0]['exit_code'] == 0
              and 'ValueError: checkpoint SHA differs' in (log/'audit.log').read_text(),
              'expected completed training and stopped initial audit lineage')
    value = dict(version=2, stage='cpu_training_audit_only', binding=train_pin,
                 process=freeze.pin(root/'process.json'), training=process['training'],
                 prior_audit_console=freeze.pin(log/'audit.log'), prior_stop=freeze.pin(log/'stopped.json'),
                 executable=freeze.pin(__file__),
                 correction='verify enriched public declaration by path and SHA, and verify size separately',
                 training_restarted=False, native_steps=0, later_partitions_authorized=False)
    return cfg, value, original_binding['inputs'], process


def load_public(item, gate):
    identity = {k: item[k] for k in ('path', 'sha256')}
    with gate.operation(item['path'], 'hash'):
        p.require(freeze.pin(item['path']) == identity and Path(item['path']).stat().st_size == item['size_bytes'],
                  'public weights SHA or size differs')
    with gate.operation(item['path'], 'load'):
        return torch.load(item['path'], map_location='cpu', weights_only=True)


def run():
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'fresh CPU audit requires hidden CUDA')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    cfg, value, inputs, process = definition()
    p.require(json.loads(BINDING.read_text()) == value and process['pid'] != os.getpid(), 'read-only audit binding drift')
    root = Path(cfg['output'])/'train'
    e.previous.durable_json(root/'audit-v2-started.json', dict(pid=os.getpid(), binding=freeze.pin(BINDING)))
    gate = e.PayloadGate(cfg, inputs, audit=True)
    with gate.installed(), zero_update_guard(), torch.no_grad():
        public = load_public(inputs['public_weights'], gate)
        report = original.audit_training(cfg, json.loads((root/'training.json').read_text()),
            original.real_profile(cfg), public, gate=gate, expected_inputs=inputs)
    p.require(not gate.denials, 'audit payload denial')
    e.previous.durable_json(root/e.AUDIT_OUTPUT, {**report, 'training': value['training'],
        'binding': value['binding'], 'audit_binding': freeze.pin(BINDING), 'audit_version': 2,
        'pid': os.getpid(), 'training_restarted': False})
    print(json.dumps({k: v for k, v in report.items() if k != 'targets'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'run'))
    args = parser.parse_args()
    if args.action == 'prepare':
        _, value, _, _ = definition()
        e.previous.durable_json(BINDING, value)
        print(BINDING)
    else:
        run()
