"""Task1 checkpoint/head/loss diagnosis and one matched-cache support sweep."""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments import libero_v3_source_abc_eval_recovery as r
from experiments.libero_formal_execution import Ledger
from experiments.libero_action_component_audit_execution import zero_update_guard
from experiments.run_libero_v3_source_abc import FeatureCache
from src.algorithms.libero_spatial_readout_policy_v3 import make_visual_readout_policy_v3
from src.skills.libero_pick_place_spt_v3 import validate_policy
from src.skills.libero_pick_place_spt import LiberoStructuredContextEncoder

ROOT = r.ROOT
LOG = ROOT / 'logs/libero-v3-task1-initialization-diagnostic-20261123-v1'
OUT = ROOT / 'results/libero-v3-task1-initialization-diagnostic-20261123-v1'
CONFIG = ROOT / 'configs/libero-v3-task1-initialization-diagnostic_v1.json'
BINDING = ROOT / 'configs/libero-v3-task1-initialization-binding_v1.json'
TEST = 'tests/test_libero_v3_task1_initialization_diagnostic.py'
DOC = 'docs/libero-v3-task1-initialization-diagnostic-protocol-2026-11-23.md'
THIS = 'experiments/diagnose_libero_v3_task1_initialization.py'


def head_parts(template_weight, template_bias, projection, context):
    if (template_weight.shape != (7,256) or template_bias.shape != (7,)
        or projection.shape != (1799,11) or context.shape != (11,)):
        raise ValueError('fixed action-head/context dimensions required')
    delta = F.linear(context.unsqueeze(0), projection).squeeze(0)
    return template_weight + delta[:1792].reshape(7,256), template_bias + delta[1792:], delta


def loss_summary(losses):
    values = np.asarray(losses, dtype=np.float64)
    if values.shape != (500,) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('exact500 finite pre-update minibatch losses required')
    return dict(first=float(values[0]), last_pre_update=float(values[-1]),
        first50_mean=float(values[:50].mean()), last50_mean=float(values[-50:].mean()),
        last100_mean=float(values[-100:].mean()),
        blocks50=[float(values[i:i+50].mean()) for i in range(0,500,50)],
        interpretation='stochastic pre-update training batches; not post500 whole-support error or generalization')


def support_mse(prediction, actions, mask):
    if (prediction.shape != actions.shape or prediction.shape[-1]!=7 or mask.shape != prediction.shape[:-1]
            or mask.dtype != np.bool_ or not mask.any()):
        raise ValueError('paired7D predictions and nonempty boolean mask required')
    if not np.isfinite(prediction).all() or not np.isfinite(actions).all(): raise ValueError('finite values required')
    error = (prediction.astype(np.float64)-actions.astype(np.float64))**2
    return dict(valid_frames=int(mask.sum()), MSE=float(error[mask].sum()/(7*mask.sum())),
        per_dimension_MSE=error[mask].mean(axis=0).tolist())


def metadata():
    _,_,old = r.preflight(r.BINDING)
    cfg,_ = r.parent.preflight(r.parent.binding_path('train'),'train')
    training = json.loads((Path(cfg['output'])/'train/training.json').read_text())
    sources = [x for x in training['sources'] if x['probe']==1]
    targets = [x for x in training['targets'] if x['probe']==1]
    r.require(len(sources)==6 and len(targets)==9,'only task1 fold checkpoints')
    cache = next(x for f in training['folds'] if f['probe']==1 for x in f['caches'] if x['task']==1 and x['role']=='meta_support')
    r.require(len(cache['windows'])==422 and sum(x['valid_length'] for x in cache['windows'])==4059,'frozen task1 support grid')
    learning=json.loads((ROOT/'configs/libero_spatial_bc_policy_candidate_v1.json').read_text())
    family=json.loads((ROOT/'configs/libero_spatial_skill_family_candidate_v1.json').read_text())
    encoder=LiberoStructuredContextEncoder(learning['context_encoder'])
    contexts={str(t):encoder.encode(encoder.binding(next(x for x in family['tasks'] if x['task_id']==t))).tolist()
        for t in [0,1,3,4,7]}
    caps=dict(checkpoint_sha=30,checkpoint_load=15,checkpoint_tensor_hash=15,model_construct=3,
        initial_hash=9,head_forms=30,source_sha=1,window_cache=1,hdf5_opens=2,hdf5_slices=2110,
        dataset_items=422,cache_image_rows=8440,cache_encoder=106,policy_forward=477,spatial_readout=954,
        final_state_checks=18,backwards=0,optimizer_updates=0,native_steps=0,initial_reads=0,query_reads=0,sealed_role_reads=0)
    return dict(kind='task1_initialization_read_only_diagnostic_v1',parent_binding=r.pin(r.BINDING),
        training_completion=r.parent.training_receipt(cfg),sources=sources,targets=targets,
        expected_cache=cache,contexts=contexts,policy=cfg['policy'],runtime=cfg['runtime'],versions=cfg['versions'],
        data_root=cfg['data_root'],caps=caps,output=str(OUT),
        allowed_data='task1 meta_support demos0..29 causal t>=1 only; whole-container SHA is byte provenance',
        source_update_tasks=[0,3,4,7],training_updates=0,physical_steps=0,gradients=0,
        loss='unchanged_uniform_masked7D_MSE',validation_authorized=False,heldout_authorized=False,
        ablation_training_authorized=False,no_retry=True),old


def prepare():
    cfg,old=metadata()
    proof=json.loads((LOG/'verification.json').read_text())
    r.require(proof['tests_passed']>=8 and proof['research_payload_reads']==0,'synthetic diagnostic validation required')
    r.require(all(r.pin(x['path'])==x for x in proof['tested_code']),'code changed after tests')
    r.durable_json(CONFIG,cfg)
    deps={x['path']:x for x in old['code_dependencies']}
    for p in [ROOT/THIS,ROOT/TEST,ROOT/DOC,CONFIG,r.BINDING]: deps[str(p)]=r.pin(p)
    r.durable_json(BINDING,dict(status='bound_before_task1_diagnostic_payload',config=r.pin(CONFIG),
        dependencies=[deps[k] for k in sorted(deps)],validation=[r.pin(LOG/n) for n in ['verification.json','tests-final.log','environment.log']],
        checkpoint_pins=[x['checkpoint'] for x in cfg['sources']+cfg['targets']],
        research_payload_reads_before_binding=0,research_payload_SHA_before_binding=0))
    return preflight()


def preflight():
    cfg,old=metadata();b=json.loads(BINDING.read_text())
    r.require(cfg==json.loads(CONFIG.read_text()) and b['config']==r.pin(CONFIG)
        and b['status']=='bound_before_task1_diagnostic_payload','diagnostic config changed')
    for item in b['dependencies']+b['validation']: r.require(r.pin(item['path'])==item,'diagnostic dependency changed')
    closure={x['path']:x['sha256'] for x in b['dependencies']}
    r.require({x['path']:x['sha256'] for x in old['code_dependencies']}.items()<=closure.items(),'parent closure missing')
    for p in [ROOT/THIS,ROOT/TEST,ROOT/DOC,CONFIG,r.BINDING]: r.require(closure.get(str(p))==r.pin(p)['sha256'],'unbound component')
    r.require(b['checkpoint_pins']==[x['checkpoint'] for x in cfg['sources']+cfg['targets']]
        and b['research_payload_reads_before_binding']==b['research_payload_SHA_before_binding']==0,'payload declarations changed')
    return cfg,b


class Gate(r.parent.PayloadGate):
    def __init__(self,cfg,*,audit=False):
        super().__init__();self.allowed={}
        if not audit:
            self.allowed={x['checkpoint']['path']:{'hash','load'} for x in cfg['sources']+cfg['targets']}
            self.allowed[cfg['expected_cache']['source']['path']]={'hash','load'}
            self.allowed[str(OUT/'readouts.npz')]={'hash','write'}
        else:self.allowed[str(OUT/'readouts.npz')]={'hash','load'}
    def operation(self,path,kind):
        r.require(kind in self.allowed.get(str(Path(path).resolve()),set()),'outside diagnostic payload scope')
        return super().operation(path,kind)


def run():
    cfg,_=preflight();device,gpu=r.parent.runtime(cfg)
    OUT.mkdir(exist_ok=False);r.fsync_directory(OUT.parent)
    r.durable_json(OUT/'started.json',dict(binding=r.pin(BINDING),pid=os.getpid(),GPU=gpu,no_retry=True))
    gate=Gate(cfg);ledger=Ledger(cfg['caps'],seconds=600);e=r.parent.base
    cps={};models={};heads=[];curves=[];packets={}
    def norm(x):return float(torch.linalg.vector_norm(x.double()))
    try:
        with gate.installed(),zero_update_guard(),torch.no_grad():
            for row in cfg['sources']+cfg['targets']:
                item=row['checkpoint'];r.parent.checked_pin(gate,ledger,'checkpoint_sha',item)
                with gate.operation(item['path'],'load'):cp=ledger.call('checkpoint_load',torch.load,item['path'],map_location='cpu',weights_only=True)
                source=row in cfg['sources'];key=('source' if source else 'target',row['seed'],row['arm'])
                r.require(cp['identity']==dict(probe=1,seed=row['seed'],arm=row['arm']) and cp['updates']==(50 if source else 500),'checkpoint identity')
                r.require(ledger.call('checkpoint_tensor_hash',e.tensor_hash,cp['state_dict'])==cp['final_hash'],'checkpoint tensor hash')
                r.require(sum(cp['state_dict'][n].numel() for n in cp['parameter_names'])==(1518933 if source else 1499144),'generator/policy capacity')
                del cp['optimizer'];cps[key]=cp
            for seed in r.parent.SEEDS:
                model=ledger.call('model_construct',make_visual_readout_policy_v3,cfg['policy'],arm='spatial_coordinates_zero_xyz',seed=seed,public_state=None)
                a=cps[('target',seed,'A_original')];state=model.state_dict();active={n for n,_ in validate_policy(model)}
                for name in state:
                    if name not in active:state[name].copy_(a['state_dict'][name])
                r.require(ledger.call('initial_hash',e.tensor_hash,state)==a['initial_hash'],'reconstructed A initialization differs')
                for arm in r.parent.ARMS:
                    target=cps[('target',seed,arm)]
                    if arm=='A_original':
                        iw,ib=state['action_head.weight'],state['action_head.bias'];delta=torch.zeros(1799)
                        template_bias=ib;inactive=[];inactive_max=0.
                    else:
                        source=cps[('source',seed,arm)];s=source['state_dict']
                        projection=s['context_to_action_head.weight'];template={n[len('template.'):]:v for n,v in s.items() if n.startswith('template.')}
                        used=torch.stack([torch.tensor(cfg['contexts'][str(t)]) for t in cfg['source_update_tasks']]).any(0)
                        inactive=torch.where(~used)[0].tolist();inactive_max=float(projection[:,~used].abs().max())
                        packet=f'{seed}_{arm}';packets[packet+'_projection']=projection.numpy().copy()
                        packets[packet+'_weight']=template['action_head.weight'].numpy().copy();packets[packet+'_bias']=template['action_head.bias'].numpy().copy()
                        for task in [0,1,3,4,7]:
                            w,b,change=ledger.call('head_forms',head_parts,template['action_head.weight'],template['action_head.bias'],projection,torch.tensor(cfg['contexts'][str(task)]))
                            if task==1:iw,ib,delta=w,b,change
                        initial=dict(template);initial['action_head.weight']=iw;initial['action_head.bias']=ib
                        r.require(ledger.call('initial_hash',e.tensor_hash,initial)==target['initial_hash'],'canonical CPU G(z) initialization differs')
                        template_bias=template['action_head.bias']
                    heads.append(dict(seed=seed,arm=arm,initial_bias_L2=norm(ib),template_bias_L2=norm(template_bias),
                        residual_bias_L2=norm(delta[1792:]),residual_weight_F=norm(delta[:1792]),initial_weight_F=norm(iw),
                        initial_bias=ib.tolist(),residual_bias=delta[1792:].tolist(),
                        final_bias_L2=norm(target['state_dict']['action_head.bias']),
                        bias_adaptation_L2=norm(target['state_dict']['action_head.bias']-ib),
                        inactive_context_columns=inactive,inactive_column_max_abs=inactive_max))
                    row=next(x for x in cfg['targets'] if x['seed']==seed and x['arm']==arm)
                    curves.append(dict(seed=seed,arm=arm,batch_hash=row['batch_hash'],**loss_summary(row['losses'])))
                model.load_state_dict(a['state_dict'],strict=True);model.eval();models[seed]=model
            # Reuse the already audited frozen backbone; no public-weight file load.
            encoder_model=models[r.parent.SEEDS[0]].to(device)
            inputs=dict(sources={'1':cfg['expected_cache']['source']})
            arrays,cache=FeatureCache(cfg,inputs,encoder_model.visual_encoder,gate,ledger).build(1,'meta_support')
            r.require(cache==cfg['expected_cache'],'task1 rebuilt cache differs from exact Step3 bytes/metadata')
            packets['actions']=arrays['actions'].numpy();packets['valid_mask']=arrays['valid_mask'].numpy()
            scores=[]
            for seed in r.parent.SEEDS:
                model=models[seed].to(device)
                for arm in r.parent.ARMS:
                    cp=cps[('target',seed,arm)];model.load_state_dict(cp['state_dict'],strict=True);model.eval();validate_policy(model)
                    before=ledger.call('final_state_checks',e.tensor_hash,model.state_dict());r.require(before==cp['final_hash'],'support model reload differs')
                    def compute(key,fn,*args,**kwargs):
                        r.require(key=='spatial_readout' and args[0].shape[0]<=80,'only cached spatial readout allowed')
                        return ledger.call('spatial_readout',fn,*args,**kwargs)
                    model.compute_guard=compute;pred=[]
                    for start in range(0,422,8):
                        fields=[arrays[k][start:start+8].to(device) for k in ['agentview_features','eye_in_hand_features','joint_states','gripper_states']]
                        p,_=ledger.call('policy_forward',model.forward_feature_sequence,*fields)
                        pred.append(p.cpu())
                    prediction=torch.cat(pred);error=(prediction.double()-arrays['actions'].double())**2
                    mask=arrays['valid_mask'];mse=float(error[mask].sum()/(7*int(mask.sum())))
                    r.require(ledger.call('final_state_checks',e.tensor_hash,model.state_dict())==before,'support sweep changed weights')
                    packets[f'{seed}_{arm}_prediction']=prediction.numpy()
                    scores.append(dict(seed=seed,arm=arm,valid_frames=int(mask.sum()),MSE=mse,per_dimension_MSE=error[mask].mean(0).tolist()))
                model.to('cpu')
            for row in cfg['sources']+cfg['targets']:r.parent.checked_pin(gate,ledger,'checkpoint_sha',row['checkpoint'])
            item=r.save_archive(OUT/'readouts.npz',packets,gate)
        r.require(all(v['attempted']==v['completed']==cfg['caps'][k] for k,v in ledger.counts.items()),'diagnostic operation envelope incomplete')
        r.durable_json(OUT/'diagnostic.json',dict(status='complete_task1_diagnostic_pending_CPU_audit',binding=r.pin(BINDING),pid=os.getpid(),
            heads=heads,curves=curves,support=scores,cache=cache,readouts=item,contexts=cfg['contexts'],
            ledger=ledger.snapshot(),payload_events=gate.events,denied_payloads=gate.denials))
        print(json.dumps(dict(status='complete_task1_diagnostic_pending_CPU_audit',support=scores,heads=heads)),flush=True)
    except BaseException as error:
        r.durable_json(OUT/'stopped.json',dict(status='stopped_no_retry',error=repr(error),ledger=ledger.snapshot(),payload_events=gate.events));raise


def audit():
    cfg,_=preflight();r.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','fresh CPU audit')
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    raw=json.loads((OUT/'diagnostic.json').read_text());r.require(raw['pid']!=os.getpid(),'fresh PID required')
    gate=Gate(cfg,audit=True);checks=0
    with gate.installed(),zero_update_guard():
        with gate.operation(raw['readouts']['path'],'hash'):r.require(r.pin(raw['readouts']['path'])==raw['readouts'],'derived readouts SHA')
        with gate.operation(raw['readouts']['path'],'load'):
            with np.load(raw['readouts']['path'],allow_pickle=False) as z:arrays={k:z[k] for k in z.files}
        for row in raw['support']:
            score=support_mse(arrays[f"{row['seed']}_{row['arm']}_prediction"],arrays['actions'],arrays['valid_mask'])
            r.require(score['valid_frames']==4059 and abs(score['MSE']-row['MSE'])<=1e-12
                and np.max(np.abs(np.array(score['per_dimension_MSE'])-row['per_dimension_MSE']))<=1e-12,'independent support MSE');checks+=3
        for row in raw['heads']:
            if row['arm']=='A_original':continue
            key=f"{row['seed']}_{row['arm']}";projection=arrays[key+'_projection'];delta=projection.astype(np.float64)@np.array(cfg['contexts']['1'],np.float64)
            bias=arrays[key+'_bias'].astype(np.float64)+delta[1792:]
            r.require(abs(np.linalg.norm(bias)-row['initial_bias_L2'])<1e-7
                and abs(np.linalg.norm(delta[1792:])-row['residual_bias_L2'])<1e-7,'independent generated bias norm');checks+=2
        r.require(raw['cache']==cfg['expected_cache'] and raw['denied_payloads']==[],'cache/provenance differs');checks+=2
        for key,value in raw['ledger']['counts'].items():r.require(value==dict(attempted=cfg['caps'][key],completed=cfg['caps'][key]),'actual count differs');checks+=1
    result=dict(status='passed_independent_task1_initialization_and_support_audit',checks=checks,pid=os.getpid(),
        primary=r.pin(OUT/'diagnostic.json'),binding=r.pin(BINDING),readouts=raw['readouts'],
        source_HDF5_reads=0,checkpoint_loads=0,model_forwards=0,gradients=0,updates=0,native_steps=0)
    r.durable_json(OUT/'independent-audit.json',result)
    r.durable_json(OUT/'completion.json',dict(status='complete_independently_audited_task1_diagnostic',primary=result['primary'],audit=r.pin(OUT/'independent-audit.json')))
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();group=parser.add_mutually_exclusive_group(required=True)
    for mode in ['prepare','run','audit']:group.add_argument('--'+mode,action='store_true')
    args=parser.parse_args()
    if args.prepare:prepare()
    elif args.run:run()
    else:audit()
