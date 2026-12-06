"""One bound four-arm480 evaluation; durable episodes and strict public reset."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_inner_horizon_evaluation as e
from experiments.run_libero_v3_inner_horizon import real_profile
from experiments.run_libero_v3_source_abc import evaluation_native_guard,predict
from experiments.libero_action_component_audit_execution import zero_update_guard


def run_core(cfg,lineage,profile,*,gate,ledger,device,initial_loader,adapter_factory):
    output=Path(cfg['output'])/'eval';output.mkdir(parents=True,exist_ok=False);e.fsync_directory(output.parent)
    rows=[];receipts=[];banks={};reset_refs={}
    def progress(pending=None):
        e.durable_json(output/'progress.json',dict(status='episode_admitted' if pending else 'completed_episode_boundary',
            completed_episodes=len(rows),last_episode=rows[-1]['episode_id'] if rows else None,pending_episode=pending,
            reserved_in_flight_native_steps=305 if pending else 0,completed_ledger=ledger.snapshot(),no_automatic_retry=True),replace=True)
    try:
        with zero_update_guard(),torch.no_grad():
            for task in [0,1]:
                ledger.begin('initial_reads');ledger.begin('numeric_rows',20)
                banks[task],receipt=initial_loader(task)
                e.require(len(banks[task])==20 and receipt['numeric_rows_decoded']==list(range(20))
                    and receipt['source_path']==cfg['initial_banks'][str(task)]['path']
                    and receipt['container_sha256']==cfg['initial_banks'][str(task)]['sha256']
                    and receipt['skipped_rows_numerically_decoded']==[] and receipt['used_pickle_or_torch_deserialization'] is False,'source initial rows0..19 only')
                ledger.finish('initial_reads');ledger.finish('numeric_rows',20);receipts.append(dict(probe=task,**receipt))
            for target in lineage['targets']:
                probe,seed,arm=(target[k] for k in ['probe','seed','arm']);item=target['checkpoint']
                e.base.checked_pin(gate,ledger,'checkpoint_sha',item)
                with gate.operation(item['path'],'load'):cp=ledger.call('checkpoint_load',torch.load,item['path'],map_location='cpu',weights_only=True)
                e.require(cp['identity']==dict(probe=probe,seed=seed,arm=arm) and cp['updates']==500
                    and cp['initial_hash']==target['initial_hash'] and cp['initial_frozen']==target['frozen'],'audited last500 provenance')
                model=ledger.call('models',profile['blank_policy'],seed,None).to(device);model.load_state_dict(cp['state_dict'],strict=True);model.eval()
                route=profile['validate'](model)
                e.require([n for n,p in route]==cp['parameter_names'] and sum(p.numel() for n,p in route)==profile['policy_parameters'],'same parameter route/capacity')
                before=ledger.call('weight_checks',e.tensor_hash,model.state_dict());frozen=ledger.call('frozen_checks',e.frozen_hash,model)
                e.require(before==cp['final_hash'] and frozen==cp['initial_frozen'],'checkpoint tensor/frozen signatures')
                adapter=ledger.call('adapters',adapter_factory,probe,banks[probe])
                try:
                    with evaluation_native_guard(adapter,ledger) as native:
                        for job in [r for r in lineage['jobs'] if (r['probe_task'],r['seed'],r['arm'])==(probe,seed,arm)]:
                            e.require(ledger.counts['native_steps']['attempted']+305<=cfg['native_steps_max'],'whole episode reservation exceeds cap')
                            progress(job['episode_id']);native.update(resetting=True,zeros=0)
                            obs,info=ledger.call('resets',adapter.reset,initial_state_index=job['initial_state_index']);native['resetting']=False
                            e.require(native['zeros']==5 and info['step_count']==0 and not info['success'],'reset bookkeeping')
                            summary=ledger.call('observations',e.base.observation_summary,obs);key=(probe,seed,job['initial_state_index'])
                            if key in reset_refs:e.require(summary==reset_refs[key],'all4 arm reset differs; strict zero tolerance')
                            else:reset_refs[key]=summary
                            observations={k:[obs[k].copy()] for k in e.base.SHAPES};summaries=[summary]
                            actions=[];rewards=[];terms=[];truncs=[]
                            for step in range(300):
                                action=predict(model,obs,device,ledger);ledger.begin('policy_actions');native['pending']=action.copy()
                                obs,reward,terminated,truncated,info=adapter.step(action);ledger.finish('policy_actions')
                                e.require(native['pending'] is None and type(terminated) is type(truncated) is bool
                                    and np.isfinite(reward) and info['step_count']==step+1 and info['success'] is terminated
                                    and not (terminated and truncated),'native endpoint agreement')
                                summary=ledger.call('observations',e.base.observation_summary,obs);summaries.append(summary)
                                for k in e.base.SHAPES:observations[k].append(obs[k].copy())
                                actions.append(action);rewards.append(reward);terms.append(terminated);truncs.append(truncated)
                                if terminated or truncated:break
                            e.require(terminated or (truncated and len(actions)==300),'complete success or horizon300 timeout required')
                            arrays={k:np.stack(v) for k,v in observations.items()}
                            arrays.update(actions=np.array(actions,np.float32),rewards=np.array(rewards,np.float64),
                                terminated=np.array(terms,bool),truncated=np.array(truncs,bool))
                            archive=ledger.call('archive_writes',e.save_archive,output/(job['episode_id']+'.npz'),arrays,gate)
                            row=dict(**job,success=terminated,terminal_step=len(actions),reset=summaries[0],terminal=summary,
                                observation_sequence_sha256=e.json_hash(summaries),archive=archive,checkpoint=item,reset_zero_steps=5)
                            e.append_journal(output/'episodes.jsonl',row);rows.append(row)
                            ledger.begin('episodes');ledger.finish('episodes');progress()
                finally:adapter.close()
                e.require(ledger.call('weight_checks',e.tensor_hash,model.state_dict())==before
                    and ledger.call('frozen_checks',e.frozen_hash,model)==frozen,'evaluation changed weights')
                profile['validate'](model);del model,cp
            decision=e.decision(rows)
            result=dict(status=e.STATUS,profile=profile['name'],rows=rows,decision=decision,initial_access=receipts,
                ledger=ledger.snapshot(),payload_events=gate.events,denied_payloads=gate.denials,no_automatic_retry=True)
            e.durable_json(output/'evaluation.json',result);progress();return result
    except BaseException as error:
        e.durable_json(output/'stopped.json',dict(status='stopped_context_free_eval_no_retry',error=repr(error),
            rows=rows,ledger=ledger.snapshot(),payload_events=gate.events,denied_payloads=gate.denials));raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    cfg,lineage,_=e.preflight(args.binding);device,gpu=e.train.runtime(cfg);e.claim(cfg,e.pin(args.binding))
    gate=e.PayloadGate(cfg,lineage);ledger=e.BudgetLedger(cfg)
    from src.environments.libero_initial_state_reader import inspect_initial_bank_header,load_initial_state_rows
    from experiments.run_libero_bc_closed_loop_attribution import _build_injected_adapter
    def initial(task):
        item=cfg['initial_banks'][str(task)]
        with gate.operation(item['path'],'load'):
            header=inspect_initial_bank_header(item['path'],item)
            return load_initial_state_rows(item['path'],{**item,'pickle_header_sha256':header['pickle_header_sha256']},list(range(20)),authorized_indices=list(range(20)))
    def adapter(task,states):
        return _build_injected_adapter(suite_name='libero_spatial',task_id=task,seed=20261022,image_size=128,
            max_episode_steps=300,stabilization_steps=5,initial_states=states)
    with gate.installed():
        result=run_core(cfg,lineage,real_profile(cfg),gate=gate,ledger=ledger,device=device,initial_loader=initial,adapter_factory=adapter)
    e.durable_json(Path(cfg['output'])/'eval/process.json',dict(binding=e.pin(args.binding),config=e.pin(e.CONFIG),
        lineage=e.pin(e.LINEAGE),contract=e.pin(e.CONTRACT),pid=os.getpid(),GPU=gpu,ledger=result['ledger'],device=str(device),
        dtype='float32',deterministic=torch.are_deterministic_algorithms_enabled(),torch_threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(),matmul_TF32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_TF32=torch.backends.cudnn.allow_tf32,CUBLAS_WORKSPACE_CONFIG=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        CPU_thread_environment={k:os.environ.get(k) for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']}))
    print(json.dumps(dict(status=result['status'],episodes=len(result['rows']))),flush=True)


if __name__=='__main__':main()
