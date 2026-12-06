"""Full-envelope invented validation workloads in fresh CPU processes."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import torch

from experiments import audit_libero_v3_adam_reptile_validation as audit
from experiments import libero_v3_adam_reptile_validation_algorithm as alg
from experiments import libero_v3_adam_reptile_validation_protocol as p
from experiments import run_libero_v3_adam_reptile_validation as run
from experiments.libero_action_component_audit_execution import zero_update_guard
from src.algorithms import libero_bc_fomaml_inner_horizon_v1 as bc


def training(root,stage):
    sys.path.insert(0,str(p.ROOT/'tests'))
    from test_libero_v3_source_abc_execution import human_only, setup_human, TinyPolicy, tiny_validate
    from test_libero_v3_inner_horizon_execution import TinyConstantGenerator

    with human_only(root) as denied:
        if stage=='train':
            setup_human(root)
            cfg=p.make_science()
            cfg.update(output=str(root/'output'),checkpoints=str(root/'checkpoints'),data_root=str(root/'input'))
            inputs=json.loads((root/'inputs.json').read_text())
            manifest=json.loads((root/'manifest.json').read_text())
            for task in p.TASKS:
                path=root/f'input/{task}.hdf5'
                shutil.copyfile(root/'input/0.hdf5',path)
                entry={**run.base.pin(path),'size_bytes':path.stat().st_size}
                inputs['sources'][str(task)]=entry
                row=next(x for x in manifest['files'] if x['task_id']==task)
                row.update(entry,path=path.name)
            public=inputs['public_weights']
            public['size_bytes']=Path(public['path']).stat().st_size
            for tag,record in [('science',cfg),('scope',inputs),('manifest-validation',manifest)]:
                run.base.durable_json(root/(tag+'.json'),record)
        else:
            cfg=json.loads((root/'science.json').read_text())
            inputs=json.loads((root/'scope.json').read_text())
        profile=run.real_profile(cfg)
        ledger=run.BudgetLedger(cfg)

        def factory(seed,_public):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                template=TinyPolicy()
            def readout(key,fn,*args):
                return ledger.call(key,fn,*args)
            template.compute_guard=readout
            return {a:TinyConstantGenerator(deepcopy(template),bc.A if a==p.A else bc.C) for a in p.ARMS}

        def blank(seed,public):
            return factory(seed,public)[p.A].template

        profile.update(name='invented_adam_reptile_validation_train',factory=factory,
                       blank_policy=blank,validate=tiny_validate,
                       policy_parameters=sum(v.numel() for _,v in tiny_validate(blank(p.SEEDS[0],None))))
        gate=run.PayloadGate(cfg,inputs,audit=stage=='train-audit')
        with gate.installed(),patch.object(bc,'validate_policy',tiny_validate),patch.object(alg,'validate_policy',tiny_validate):
            if stage=='train':
                public=audit.load_public(inputs['public_weights'],gate,ledger)
                manifest=json.loads((root/'manifest-validation.json').read_text())
                def cache(*args):
                    return run.FeatureCache(*args,manifest=manifest)
                raw=run.train_core(cfg,inputs,profile,public,gate=gate,ledger=ledger,device=torch.device('cpu'),cache_factory=cache)
                run.base.durable_json(root/'process.json',dict(pid=os.getpid(),result=run.base.pin(root/'output/train/training.json')))
            else:
                process=json.loads((root/'process.json').read_text())
                result=root/'output/train/training.json'
                p.require(process['pid']!=os.getpid() and process['result']==run.base.pin(result),'fresh CPU audit')
                with torch.no_grad(),zero_update_guard():
                    public=audit.load_public(inputs['public_weights'],gate)
                    raw=audit.audit_training(cfg,json.loads(result.read_text()),profile,public,gate=gate,inputs=inputs)
                run.base.durable_json(root/'audit.json',dict(**raw,original_payload_reads=0,original_payload_hashes=0,
                                                          primary_pid=process['pid'],pid=os.getpid()))
        p.require(not denied and not gate.denials,'zero original payload scope')
        print(raw['status'],flush=True)


def evaluation(root,stage):
    from experiments import libero_v3_adam_reptile_validation_eval as ev
    from experiments import libero_v3_inner_horizon_evaluation as engine
    import numpy as np
    sys.path.insert(0,str(p.ROOT/'tests'))
    from test_libero_v3_source_abc_eval_recovery import Adapter, human_only, small_shapes, TinyPolicy, tiny_validate

    profile=dict(name='invented_adam_reptile_validation_eval',policy_parameters=7,
                 blank_policy=lambda seed,public:TinyPolicy(),validate=tiny_validate)
    with human_only(root) as denied,small_shapes():
        if stage=='eval':
            root.mkdir(exist_ok=False,parents=True)
            cfg=p.make_science()
            cfg.update(output=str(root/'output'),checkpoints=str(root/'checkpoints'),native_steps_max=146400,
                       initial_banks={})
            Path(cfg['output']).mkdir()
            Path(cfg['checkpoints']).mkdir()
            for task in p.TASKS:
                path=root/f'bank-{task}.pruned_init'
                values=np.arange(50*92,dtype=np.float64).reshape(50,92)+task*10000
                values[20:]=np.nan
                with path.open('xb') as handle:
                    torch.save(values,handle,pickle_protocol=2)
                cfg['initial_banks'][str(task)]={**run.base.pin(path),'size_bytes':path.stat().st_size}
            targets=[]
            for ident in run.identities('target'):
                task,seed,arm=ident
                model=TinyPolicy()
                sig=run.tensor_hash(model.state_dict())
                frozen=run.frozen_hash(model)
                identity=dict(probe=task,seed=seed,arm=arm)
                path=run.checkpoint_path(cfg,'target',ident)
                torch.save(dict(identity=identity,updates=500,parameter_names=['head'],state_dict=model.state_dict(),
                                initial_hash=sig,initial_frozen=frozen,final_hash=sig),path)
                targets.append(dict(**identity,checkpoint=run.base.pin(path),updates=500,
                                    initial_hash=sig,frozen=frozen))
            lineage=dict(targets=targets,jobs=p.jobs())
            run.base.durable_json(root/'science.json',cfg)
            run.base.durable_json(root/'lineage.json',lineage)
            gate=ev.PayloadGate(cfg,lineage)
            def initial(task):
                return ev.load_bank(cfg,gate,task)
            with gate.installed():
                raw=ev.run_core(cfg,lineage,profile,gate=gate,ledger=engine.BudgetLedger(cfg),
                    device=torch.device('cpu'),initial_loader=initial,adapter_factory=Adapter)
            run.base.durable_json(root/'process.json',dict(pid=os.getpid(),ledger=raw['ledger']))
        else:
            cfg=json.loads((root/'science.json').read_text())
            lineage=json.loads((root/'lineage.json').read_text())
            process=json.loads((root/'process.json').read_text())
            source=json.loads((Path(cfg['output'])/'eval/evaluation.json').read_text())
            p.require(source['ledger']==process['ledger'] and process['pid']!=os.getpid(),'fresh eval CPU audit')
            gate=ev.PayloadGate(cfg,lineage,audit=True)
            with gate.installed(),torch.no_grad(),zero_update_guard():
                raw=ev.audit_core(cfg,lineage,source,gate=gate,expected_profile=profile['name'],expected_parameters=7)
            p.require(raw['actual_operations']['native_steps']==146400 and not raw['decision']['passed'],
                      'full mock physical envelope and continue denial')
            run.base.durable_json(root/'audit.json',dict(**raw,original_payload_reads=0,original_payload_hashes=0,real_native_steps=0,
                                                        primary_pid=process['pid'],pid=os.getpid()))
        p.require(not denied and not gate.denials,'sealed evaluation scope')
        print(raw['status'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('stage',choices=('train','train-audit','eval','eval-audit'))
    args=parser.parse_args()
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','synthetic CUDA hidden')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    fn=training if args.stage.startswith('train') else evaluation
    fn(args.root.resolve(),args.stage)
