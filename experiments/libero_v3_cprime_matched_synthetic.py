"""Fresh-process CPU train and evaluation envelopes with invented inputs."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import numpy as np
import torch

from experiments import audit_libero_v3_adam_reptile_validation as public
from experiments import audit_libero_v3_cprime_matched as audit
from experiments import libero_v3_cprime_matched_protocol as p
from experiments import run_libero_v3_cprime_matched as run
from experiments.libero_formal_execution import Ledger
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as bc
from src.environments.libero_initial_state_reader import _header


def training(root,stage):
    from test_libero_v3_source_abc_execution import setup_human,TinyPolicy,tiny_validate
    from test_libero_v3_inner_horizon_execution import TinyConstantGenerator

    if stage == 'train':
        setup_human(root)
        cfg=p.science()
        cfg.update(output=str(root/'output'),checkpoints=str(root/'checkpoints'),data_root=str(root/'input'))
        (root/'output').mkdir()
        inputs=p.held.read(root/'inputs.json')
        manifest=p.held.read(root/'manifest.json')
        for task in p.TASKS:
            path=root/'input'/f'{task}.hdf5'
            shutil.copyfile(root/'input/0.hdf5',path)
            entry={**p.pin(path),'size_bytes':path.stat().st_size}
            inputs['sources'][str(task)]=entry
            row=next(x for x in manifest['files'] if x['task_id']==task)
            row.update(entry,path=path.name)
        inputs['public_weights']['size_bytes']=Path(inputs['public_weights']['path']).stat().st_size
        for name,value in (('matched-cfg',cfg),('matched-inputs',inputs),('matched-manifest',manifest)):
            run.base.durable_json(root/(name+'.json'),value)
    else:
        cfg=p.held.read(root/'matched-cfg.json')
        inputs=p.held.read(root/'matched-inputs.json')
        manifest=p.held.read(root/'matched-manifest.json')
    models=run.profile(cfg)
    ledger=run.TrainLedger(cfg)

    def factory(seed,_):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model=TinyPolicy()
        model.compute_guard=lambda key,fn,*args: ledger.call(key,fn,*args)
        return {arm:TinyConstantGenerator(deepcopy(model),bc.A if arm == p.stats.A else bc.C) for arm in p.val.ARMS}

    def blank(seed,data):
        return factory(seed,data)[p.stats.A].template

    models.update(name='invented_cprime_matched_train',blank_policy=blank,factory=factory,validate=tiny_validate,
                  policy_parameters=sum(v.numel() for _,v in tiny_validate(blank(p.SEEDS[0],None))))
    gate=run.TrainGate(cfg,inputs,audit=stage=='train-audit')

    def cache(*args):
        return run.FeatureCache(*args,manifest=manifest)

    with patch.object(bc,'validate_policy',tiny_validate):
        if stage == 'train':
            # Establish the reference with the original outer200 implementation.
            # Fixture work is separate from the measured synthetic execution.
            fixture_gate=run.TrainGate(cfg,inputs)
            fixture_budget=run.TrainLedger(cfg)
            access=run.Admission(cfg)
            fake_learner_models=deepcopy(models)
            fixture_encoder=blank(p.SEEDS[0],None).visual_encoder
            fixture_loader=cache(cfg,inputs,fixture_encoder,fixture_gate,fixture_budget)
            with fixture_gate.installed():
                caches={}
                for task in p.SOURCES:
                    for role in p.val.ROLES:
                        with fixture_gate.cache_scope(access,task,role):
                            caches[f'{task}:{role}'],_=fixture_loader.build(task,role)
            sizes={k:len(v['actions']) for k,v in caches.items()}
            refs=[]
            for seed in p.SEEDS:
                candidate=fake_learner_models['factory'](seed,None)[p.stats.C]
                candidate.template.compute_guard=None
                initial=run.prior.tensor_hash(candidate.template.state_dict())
                learner=run.prior.alg.FiveTaskBC(candidate)
                hashes=[]
                for ids in p.val.schedule(seed,sizes):
                    tasks=[run.prior.LiberoBCMetaTask(models['spis'][t],
                        run.prior.batch(caches[f'{t}:meta_support'],ids[f'{t}:meta_support'],'cpu'),
                        run.prior.batch(caches[f'{t}:meta_query'],ids[f'{t}:meta_query'],'cpu')) for t in p.SOURCES]
                    learner.step(tasks,p.stats.C)
                    hashes.append(run.base.json_hash(ids))
                refs.append(dict(seed=seed,initial_hash=initial,batches=hashes,
                                 final_hash=run.prior.tensor_hash(candidate.template.state_dict())))
            targets=[dict(task=t,seed=s,batch_hash=run.base.json_hash(p.target_schedule(s,40,t)))
                     for t,s,_ in p.identities()]
            lineage=dict(prefixes=refs,targets=targets,
                source_cache_hashes={f"{r['task']}:{r['role']}":r['cache_hash'] for r in fixture_loader.records})
            del caches
            run.base.durable_json(root/'matched-lineage.json',lineage)
            with gate.installed():
                public_state=public.load_public(inputs['public_weights'],gate,ledger)
                run.train_core(cfg,inputs,lineage,models,public_state,gate=gate,ledger=ledger,
                               device=torch.device('cpu'),cache_factory=cache)
            run.base.durable_json(root/'train-process.json',dict(pid=os.getpid(),raw=p.pin(root/'output/train/training.json')))
        else:
            process=p.held.read(root/'train-process.json')
            assert process['pid'] != os.getpid() and process['raw'] == p.pin(root/'output/train/training.json')
            lineage=p.held.read(root/'matched-lineage.json')
            with gate.installed(),torch.no_grad(),run.replay.original.zero_update_guard():
                public_state=public.load_public(inputs['public_weights'],gate)
                proof=audit.audit_train(cfg,inputs,lineage,p.held.read(process['raw']['path']),models,public_state,gate)
            run.base.durable_json(root/'train-audit.json',dict(**proof,original_payload_reads=0,real_native_steps=0,
                                                               pid=os.getpid(),primary_pid=process['pid']))
    assert not gate.denials


def evaluation(root,stage):
    from test_libero_v3_source_abc_eval_recovery import Adapter, observation, profile, small_shapes

    with small_shapes():
        models=profile()
        if stage == 'eval':
            cfg=p.held.read(root/'matched-cfg.json')
            cfg.update(output=str(root/'output-eval'),checkpoints=str(root/'eval-checkpoints'),
                       initial_banks={},heldout_offsets={})
            Path(cfg['output']).mkdir()
            Path(cfg['checkpoints']).mkdir()
            for task in p.TASKS:
                path=root/f'{task}.pruned_init'
                values=np.arange(50*92,dtype=np.float64).reshape(50,92)+task*10000
                with path.open('xb') as handle:
                    torch.save(values,handle,pickle_protocol=2)
                cfg['initial_banks'][str(task)]={**p.pin(path),'size_bytes':path.stat().st_size}
                if task in p.held.TASKS:
                    _,offset,_=_header(path)
                    def size(array):
                        return len(array.tobytes().decode('latin-1').encode('utf-8'))
                    cfg['heldout_offsets'][str(task)] = dict(selected_offset=offset+size(values[:20]),
                        selected_utf8_bytes=size(values[20:40]),bank_sha256_declared=p.pin(path)['sha256'],
                        selected_row_sha256={str(i):hashlib.sha256(values[i].tobytes()).hexdigest() for i in range(20,40)})
            lineage=dict(reset_refs=[run.e.base.observation_summary(observation(job['probe_task'],
                        job['initial_state_index']-p.initial_indices(job['probe_task'])[0])) for job in p.jobs()])
            targets=[]
            for ident in p.identities():
                t,s,a=ident
                model=models['blank_policy'](s,None)
                state=model.state_dict()
                sig=run.e.tensor_hash(state)
                frozen=run.e.frozen_hash(model)
                identity=dict(probe=t,seed=s,arm=a)
                path=p.checkpoint(cfg,ident)
                torch.save(dict(identity=identity,updates=500,initial_hash=sig,initial_frozen=frozen,
                                final_hash=sig,state_dict=state,parameter_names=['head']),path)
                targets.append(dict(**identity,checkpoint=p.pin(path),initial_hash=sig,frozen=frozen,updates=500))
            run.base.durable_json(root/'matched-eval-fixtures.json',dict(cfg=cfg,lineage=lineage,targets=targets))
            gate=run.EvalGate(cfg,targets)
            with gate.installed():
                run.evaluate(cfg,targets,lineage,models,gate=gate,ledger=Ledger(p.eval_caps(),seconds=3600),
                             device=torch.device('cpu'),adapter_factory=Adapter)
            run.base.durable_json(root/'eval-process.json',dict(pid=os.getpid(),raw=p.pin(root/'output-eval/eval/evaluation.json')))
        else:
            data=p.held.read(root/'matched-eval-fixtures.json')
            cfg,lineage,targets=(data[key] for key in ('cfg','lineage','targets'))
            process=p.held.read(root/'eval-process.json')
            assert process['pid'] != os.getpid() and process['raw'] == p.pin(root/'output-eval/eval/evaluation.json')
            gate=run.EvalGate(cfg,targets,audit=True)
            with gate.installed(),torch.no_grad(),run.replay.original.zero_update_guard():
                proof=audit.audit_eval(cfg,targets,lineage,p.held.read(process['raw']['path']),models,gate)
            run.base.durable_json(root/'eval-audit.json',dict(**proof,original_payload_reads=0,real_native_steps=0,
                                                              pid=os.getpid(),primary_pid=process['pid']))
    assert not gate.denials


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('step',choices=('train','train-audit','eval','eval-audit'))
    args=parser.parse_args()
    sys.path.insert(0,str(p.ROOT/'tests'))
    from test_libero_v3_source_abc_execution import human_only

    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','synthetic CPU only')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with human_only(args.root) as denied:
        (training if args.step.startswith('train') else evaluation)(args.root.resolve(),args.step)
        assert not denied
