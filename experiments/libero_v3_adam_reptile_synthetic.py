"""No-research-payload worker for the complete persisted training envelope."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from experiments import audit_libero_v3_adam_reptile as audit
from experiments import libero_v3_adam_reptile_execution as e
from experiments import libero_v3_adam_reptile_protocol as p
from experiments import run_libero_v3_adam_reptile as run
from experiments.libero_action_component_audit_execution import zero_update_guard
from src.algorithms import libero_bc_adam_reptile_v1 as learn
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as bc


def worker(root, stage):
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'synthetic workflow requires hidden GPUs')
    tests_dir = p.ROOT/'tests'
    sys.path.insert(0, str(tests_dir))
    from test_libero_v3_source_abc_execution import human_only, setup_human, TinyPolicy, tiny_validate
    from test_libero_v3_inner_horizon_execution import TinyConstantGenerator

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with human_only(root) as denied:
        if stage == 'train':
            setup_human(root)
            cfg = p.make_science()
            cfg.update(output=str(root/'output'), checkpoints=str(root/'checkpoints'), data_root=str(root/'input'))
            e.previous.durable_json(root/'reptile-config.json', cfg)
        else:
            cfg = json.loads((root/'reptile-config.json').read_text())
        inputs = json.loads((root/'inputs.json').read_text())
        gate = e.PayloadGate(cfg, inputs, audit=stage == 'audit')
        ledger = e.ledger(cfg)
        profile = run.real_profile(cfg)

        def factory(seed, _public):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                template = TinyPolicy()
            def projection(key, fn, *args):
                # Use the same observed counter for the two miniature readouts.
                return ledger.call(key, fn, *args)
            template.compute_guard = projection
            return {arm: TinyConstantGenerator(deepcopy(template), p.parent.ARMS[0 if arm == p.A else 3])
                    for arm in p.ARMS}

        def blank(seed, public):
            return factory(seed, public)[p.A].template

        profile.update(name='invented_adam_reptile_only', factory=factory, blank_policy=blank, validate=tiny_validate,
                       policy_parameters=sum(v.numel() for _, v in tiny_validate(blank(p.SEEDS[0], None))))
        item = inputs['public_weights']
        with gate.installed(), patch.object(bc, 'validate_policy', tiny_validate), patch.object(learn, 'validate_policy', tiny_validate):
            if stage == 'train':
                e.previous.checked_pin(gate, ledger, 'public_sha', item)
                with gate.operation(item['path'], 'load'):
                    public = ledger.call('public_load', torch.load, item['path'], weights_only=True)
                manifest = json.loads((root/'manifest.json').read_text())

                def loader(*args):
                    return run.FeatureCache(*args, manifest=manifest)

                result = run.train_core(cfg, inputs, profile, public, gate=gate, ledger=ledger,
                                        device=torch.device('cpu'), cache_factory=loader)
                e.previous.durable_json(root/'primary-process.json', dict(pid=os.getpid(),
                    training=e.pin(root/'output/train/training.json'), ledger=result['ledger']))
            else:
                process = json.loads((root/'primary-process.json').read_text())
                path = root/'output/train/training.json'
                p.require(process['pid'] != os.getpid() and process['training'] == e.pin(path), 'fresh CPU audit provenance')
                with zero_update_guard(), torch.no_grad():
                    public = e.previous.load_checkpoint(item, gate)
                    result = audit.audit_training(cfg, json.loads(path.read_text()), profile, public,
                                                  gate=gate, expected_inputs=inputs)
                rows = [dict(job, success=False) for job in p.jobs()]
                decision = p.decision(rows)
                from experiments.audit_libero_v3_adam_reptile_eval import independent_decision
                p.require(decision == independent_decision(rows) and not decision['passed']
                          and not decision['validation_authorized'], 'synthetic rejection failed')
                e.previous.durable_json(root/'audit.json', dict(**result, pid=os.getpid(), primary_pid=process['pid'],
                    research_payload_reads=0, research_payload_hashes=0, physical_steps=0, decision=decision))
        p.require(not denied and not gate.denials, 'synthetic payload denial')
        print(json.dumps(dict(status=result['status'], pid=os.getpid())), flush=True)


def evaluation_worker(root, stage):
    """Run the four-arm maximum episode envelope using small public arrays."""
    import numpy as np
    from experiments import audit_libero_v3_adam_reptile_eval as audit_eval
    from experiments import run_libero_v3_adam_reptile_eval as rollout
    from experiments import run_libero_v3_inner_horizon_eval as engine
    from src.environments.libero_initial_state_reader import inspect_initial_bank_header, load_initial_state_rows

    sys.path.insert(0, str(p.ROOT/'tests'))
    from test_libero_v3_source_abc_eval_recovery import human_only, small_shapes, TinyPolicy, tiny_validate, Adapter

    p.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'evaluation fixture CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    profile = dict(name='invented_adam_reptile_eval', policy_parameters=7,
                   blank_policy=lambda seed, state: TinyPolicy(), validate=tiny_validate)
    with human_only(root) as denied, small_shapes():
        if stage == 'eval':
            root.mkdir(parents=True, exist_ok=False)
            cfg = p.make_science()
            cfg.update(output=str(root/'output'), checkpoints=str(root/'checkpoints'),
                       native_steps_max=146400, initial_banks={})
            Path(cfg['checkpoints']).mkdir()
            for probe in p.PROBES:
                path = root/f'initial-{probe}.pruned_init'
                values = np.arange(50*92, dtype=np.float64).reshape(50, 92) + probe*10000
                values[20:] = np.nan
                with path.open('xb') as handle:
                    torch.save(values, handle, pickle_protocol=2)
                cfg['initial_banks'][str(probe)] = {**e.pin(path), 'size_bytes': path.stat().st_size}
            targets = []
            for identity in e.identities('target'):
                probe, seed, arm = identity
                model = TinyPolicy()
                signature = e.previous.tensor_hash(model.state_dict())
                frozen = e.previous.frozen_hash(model)
                row = dict(probe=probe, seed=seed, arm=arm)
                path = e.checkpoint_path(cfg, 'target', identity)
                torch.save(dict(identity=row, updates=500, parameter_names=['head'], state_dict=model.state_dict(),
                                initial_hash=signature, initial_frozen=frozen, final_hash=signature), path)
                targets.append(dict(**row, checkpoint=e.pin(path), updates=500,
                                    initial_hash=signature, frozen=frozen))
            lineage = dict(targets=targets, jobs=p.jobs())
            e.previous.durable_json(root/'config.json', cfg)
            e.previous.durable_json(root/'lineage.json', lineage)
            Path(cfg['output']).mkdir()
            gate = rollout.PayloadGate(cfg, lineage)

            def initial(task):
                item = cfg['initial_banks'][str(task)]
                with gate.operation(item['path'], 'load'):
                    header = inspect_initial_bank_header(item['path'], item)
                    return load_initial_state_rows(item['path'],
                        {**item, 'pickle_header_sha256': header['pickle_header_sha256']},
                        list(range(20)), authorized_indices=list(range(20)))

            with gate.installed():
                result = rollout.reuse_core(engine.run_core)(cfg, lineage, profile, gate=gate,
                    ledger=rollout.previous.BudgetLedger(cfg), device=torch.device('cpu'),
                    initial_loader=initial, adapter_factory=Adapter)
            e.previous.durable_json(root/'primary.json', dict(pid=os.getpid(), ledger=result['ledger']))
        else:
            cfg = json.loads((root/'config.json').read_text())
            lineage = json.loads((root/'lineage.json').read_text())
            primary = json.loads((root/'primary.json').read_text())
            raw = json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
            gate = rollout.PayloadGate(cfg, lineage, audit=True)
            p.require(primary['pid'] != os.getpid() and primary['ledger'] == raw['ledger'], 'fresh CPU audit')
            with gate.installed(), zero_update_guard(), torch.no_grad():
                result = audit_eval.audit_core(cfg, lineage, raw, gate=gate, expected_profile=profile['name'],
                                               expected_parameters=7)
            p.require(result['actual_operations']['native_steps'] == 146400
                      and not result['decision']['passed'] and not result['decision']['validation_authorized'],
                      'exact maximum envelope with rejected continuation')
            e.previous.durable_json(root/'audit.json', dict(**result, research_payload_reads=0,
                                                           real_native_steps=0, pid=os.getpid()))
        p.require(not denied and not gate.denials, 'synthetic scope differs')
        print(json.dumps(dict(status=result['status'], pid=os.getpid())), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('stage', choices=('train', 'audit', 'eval', 'eval-audit'))
    args = parser.parse_args()
    (worker if args.stage in ('train', 'audit') else evaluation_worker)(args.root.resolve(), args.stage)
