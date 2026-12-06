"""Explicit, versioned Adam-Reptile dependency closure and stage bindings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_protocol as p
from experiments import libero_v3_inner_horizon_freeze as parent
from experiments.libero_v3_source_abc_execution import declared_inputs

canonical, pin = parent.canonical, parent.pin
FROZEN = p.ROOT/'configs/libero-v3-adam-reptile-scientific-freeze_v1.json'
BINDINGS = {phase: p.ROOT/f'configs/libero-v3-adam-reptile-{phase}-binding_v1.json'
            for phase in ('train', 'eval')}
VALIDATION = p.ROOT/'logs'/p.RUN


def _read(path):
    return json.loads(Path(path).read_text())


def _pins(phase):
    named = p.ROOT/f'configs/libero-v3-adam-reptile-{phase}-whitelist_v1.json'
    return parent.dependency_pins(named, phase=phase)


def freeze_science():
    p.require(not FROZEN.exists() and not p.SCIENCE.exists(), 'immutable science already exists')
    deps = _pins('science')
    e.previous.durable_json(p.SCIENCE, p.make_science())
    e.previous.durable_json(FROZEN, dict(science=pin(p.SCIENCE), dependency_pins=deps,
        research_payload_reads=0, research_payload_hashes=0, execution_authorized=False))
    return FROZEN


def validate_science():
    cfg, frozen = _read(p.SCIENCE), _read(FROZEN)
    p.require(cfg == p.make_science() and frozen['science'] == pin(p.SCIENCE)
              and frozen['dependency_pins'] == _pins('science')
              and frozen['research_payload_reads'] == frozen['research_payload_hashes'] == 0
              and frozen['execution_authorized'] is False, 'science or explicit closure drift')
    return cfg


def _lineage(cfg):
    root = Path(cfg['output'])/'train'
    audit = _read(root/e.AUDIT_OUTPUT)
    prior = _read(root/'process.json')
    p.require(audit['status'] == e.AUDIT_STATUS and audit['binding'] == prior['binding'] == pin(BINDINGS['train'])
              and audit['training'] == prior['training'] == pin(root/'training.json')
              and audit['pid'] != prior['pid'] and audit['warm_prefix_matches'] == 840
              and audit['actual_operations']['source_backward'] == 141120
              and audit['actual_operations']['target_updates'] == 12000
              and audit['target_checkpoint_count'] == 24, 'independently audited training is required')
    targets = [{k: row[k] for k in ('probe', 'seed', 'arm', 'checkpoint', 'initial_hash', 'frozen', 'updates')}
               for row in audit['targets']]
    p.require([tuple(row[k] for k in ('probe', 'seed', 'arm')) for row in targets] == e.identities('target'),
              'audited target roster')
    for row in targets:
        identity = tuple(row[k] for k in ('probe', 'seed', 'arm'))
        p.require(row['checkpoint']['path'] == str(e.checkpoint_path(cfg, 'target', identity))
                  and row['updates'] == 500, 'audited target namespace')
    return dict(targets=targets, jobs=p.jobs(), training_audit=pin(root/e.AUDIT_OUTPUT),
                training_process=pin(root/'process.json'))


def _definition(phase):
    cfg = validate_science()
    value = dict(stage=phase, science=pin(p.SCIENCE), freeze=pin(FROZEN),
                 dependencies=_pins(phase), no_automatic_retry=True, later_partitions_authorized=False)
    if phase == 'train':
        xml = ET.parse(VALIDATION/'pytest.xml').getroot()
        suites = [xml] if xml.tag == 'testsuite' else list(xml)
        p.require(sum(int(s.get('tests', 0)) for s in suites) >= 7
                  and all(int(s.get(key, 0)) == 0 for s in suites
                          for key in ('failures', 'errors', 'skipped')), 'directed pytest proof required')
        proof = _read(VALIDATION/'synthetic-verified/audit.json')
        actual = proof['actual_operations']
        p.require(proof['status'] == e.AUDIT_STATUS and proof['warm_prefix_matches'] == 840
                  and actual['source_outer'] == 3600 and actual['source_inner'] == 124800
                  and actual['target_updates'] == 12000 and proof['checks'] > 0
                  and not proof['decision']['passed'] and proof['research_payload_reads'] == 0,
                  'complete isolated human training proof required')
        timing = _read(VALIDATION/'blank-gpu0.json')
        p.require(timing['GPU']['target_gpu'][1] == cfg['runtime']['GPU_UUID']
                  and timing['projected_train_seconds'] <= cfg['runtime']['training_and_cache_wall_seconds_max'],
                  'blank GPU budget forecast exceeds frozen cap')
        value.update(inputs=e.base.declared_inputs(cfg), validation=[pin(VALIDATION/name) for name in
                     ('synthetic-verified/audit.json', 'blank-gpu0.json', 'pytest.xml', 'environment.log')],
                     operation_caps=e.caps(cfg))
    else:
        validate(BINDINGS['train'], 'train')
        proof_path = VALIDATION/'synthetic-eval/audit.json'
        proof = _read(proof_path)
        p.require(proof['episodes'] == 480 and proof['actual_operations']['native_steps'] == 146400
                  and proof['research_payload_reads'] == proof['real_native_steps'] == 0
                  and not proof['decision']['passed'], 'full human evaluation proof required')
        value['evaluation_validation'] = pin(proof_path)
        value.update(lineage=_lineage(cfg), initial_banks=declared_inputs(cfg)['initial_banks'])
        p.require(set(value['initial_banks']) == {'0', '1'}, 'only source initial banks permitted')
        cfg.update(output=str(p.ROOT/'results'/(p.RUN+'-eval')), native_steps_max=146400,
                   initial_banks=value['initial_banks'])
    return cfg, value


def prepare(phase):
    cfg, value = _definition(phase)
    p.require(not Path(cfg['output']).exists(), 'stage already claimed')
    e.previous.durable_json(BINDINGS[phase], value)
    return BINDINGS[phase]


def validate(binding, phase):
    p.require(Path(binding).resolve() == BINDINGS[phase], 'unexpected binding path')
    cfg, expected = _definition(phase)
    p.require(_read(binding) == expected, 'binding drift')
    return cfg, expected


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('science', 'train', 'eval'))
    args = parser.parse_args()
    print(freeze_science() if args.phase == 'science' else prepare(args.phase))
