"""Fresh CPU full archive, parameter-signature and paired-gate audit."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments import libero_v3_inner_horizon_evaluation as e
from experiments.audit_libero_v3_source_abc import Checks,read_episode
from experiments.audit_libero_flip_replay import independent_summary
from experiments.libero_action_component_audit_execution import zero_update_guard


def independent_decision(rows):
    # Independent coverage enumeration and paired arithmetic. This function
    # never calls the primary decision or its compare helper.
    planned=[dict(probe_task=p,seed=s,arm=a,initial_state_index=i,
        episode_id=f'{p}-{s}-{a}-{i:02d}') for p in (0,1) for s in e.SEEDS for a in e.ARMS for i in range(20)]
    e.require(type(rows) is list and len(rows)==480 and all(type(r) is dict
        and all(r.get(k)==v and type(r.get(k)) is type(v) for k,v in j.items())
        and type(r.get('success')) is bool for r,j in zip(rows,planned)),
        'typed complete480 independent coverage')
    totals={arm:sum(int(r['success']) for r in rows if r['arm']==arm) for arm in e.ARMS}
    cells={(r['probe_task'],r['seed'],r['initial_state_index'],r['arm']):r['success'] for r in rows}
    def compare(other,gate=True):
        pairs=[(cells[p,s,i,e.B5],cells[p,s,i,other]) for p in (0,1) for s in e.SEEDS for i in range(20)]
        seeds={str(s):sum(int(cells[p,s,i,e.B5])-int(cells[p,s,i,other]) for p in (0,1) for i in range(20)) for s in e.SEEDS}
        probes={str(p):sum(int(cells[p,s,i,e.B5])-int(cells[p,s,i,other]) for s in e.SEEDS for i in range(20)) for p in (0,1)}
        delta=totals[e.B5]-totals[other]
        value=dict(control=other,candidate_successes=totals[e.B5],control_successes=totals[other],
            net=delta,per_seed=seeds,per_probe=probes,wins=sum(a and not b for a,b in pairs),
            losses=sum(b and not a for a,b in pairs),both_success=sum(a and b for a,b in pairs),
            both_fail=sum(not a and not b for a,b in pairs))
        if gate:value['passed']=(delta>=6 and min(seeds.values())>=0 and sum(v>0 for v in seeds.values())>=2 and min(probes.values())>=-3)
        return value
    comparisons={a:compare(a) for a in (e.A,e.C)}
    return dict(passed=all(x['passed'] for x in comparisons.values()),successes=totals,
        comparisons=comparisons,horizon_descriptive=compare(e.B1,False),denominator_per_arm=120,
        validation_authorized=False,heldout_authorized=False,qualification_authorized=False,
        active_SPT_updated=False,Knowledge_updated=False,historical_results_pooled=False)


def audit_core(cfg,lineage,raw,*,gate,expected_profile,expected_parameters=1499144):
    c=Checks();c.equal(raw['status'],e.STATUS,'complete480 required');c.equal(raw['profile'],expected_profile,'policy profile')
    c.equal(raw['no_automatic_retry'],True,'no retry');rows=raw['rows'];c.equal(len(rows),480,'exact480 archives')
    c.equal(lineage['jobs'],e.jobs(),'frozen job sequence')
    targets={(r['probe'],r['seed'],r['arm']):r for r in lineage['targets']}
    c.equal(list(targets),[(p,s,a) for p in [0,1] for s in e.SEEDS for a in e.ARMS],'exact24 checkpoint identities')
    resets={};actions=0;frames=0
    for row,job in zip(rows,lineage['jobs']):
        for key,value in job.items():c.require(row[key]==value and type(row[key]) is type(value),'typed episode identity/order')
        c.require(type(row['success']) is bool and type(row['terminal_step']) is int and 1<=row['terminal_step']<=300,'endpoint types')
        c.equal(row['checkpoint'],targets[(row['probe_task'],row['seed'],row['arm'])]['checkpoint'],'audited target only')
        c.equal(row['reset_zero_steps'],5,'stabilization count')
        arrays=read_episode(row['archive'],gate);n=row['terminal_step'];actions+=n;frames+=n+1
        for key,shape in e.base.SHAPES.items():
            c.require(arrays[key].shape==(n+1,*shape) and arrays[key].dtype==(np.uint8 if key.endswith('rgb') else np.float32)
                and np.isfinite(arrays[key]).all(),'public observation array')
        c.require(arrays['actions'].shape==(n,7) and arrays['actions'].dtype==np.float32
            and np.isfinite(arrays['actions']).all() and np.abs(arrays['actions']).max()<=1,'action schema')
        c.require(arrays['rewards'].shape==(n,) and arrays['rewards'].dtype==np.float64 and np.isfinite(arrays['rewards']).all(),'reward schema')
        for key in ['terminated','truncated']:
            c.require(arrays[key].shape==(n,) and arrays[key].dtype==bool and not arrays[key][:-1].any(),'no work after done')
        c.equal(bool(arrays['terminated'][-1]),row['success'],'native success');c.equal(bool(arrays['truncated'][-1]),not row['success'],'native timeout')
        if not row['success']:c.equal(n,300,'full300 timeout')
        summaries=[]
        for i in range(n+1):
            value=independent_summary({key:arrays[key][i] for key in e.base.SHAPES})
            summaries.append({k:value[k] for k in ['observation_sha256','component_sha256']})
        c.equal(summaries[0],row['reset'],'independent reset');c.equal(summaries[-1],row['terminal'],'independent endpoint')
        c.equal(e.json_hash(summaries),row['observation_sequence_sha256'],'every frame digest')
        key=(row['probe_task'],row['seed'],row['initial_state_index'])
        if key in resets:c.equal(summaries[0],resets[key],'all4 strict reset pairing')
        else:resets[key]=summaries[0]
    checkpoints=[]
    for target in lineage['targets']:
        item=target['checkpoint']
        with gate.operation(item['path'],'hash'):c.equal(e.pin(item['path']),item,'checkpoint SHA unchanged')
        with gate.operation(item['path'],'load'):cp=torch.load(item['path'],map_location='cpu',weights_only=True)
        c.equal(cp['identity'],{k:target[k] for k in ['probe','seed','arm']},'checkpoint identity');c.equal(cp['updates'],500,'last500 only')
        c.equal(cp['initial_hash'],target['initial_hash'],'training initialization provenance');c.equal(cp['initial_frozen'],target['frozen'],'training frozen provenance')
        names=cp['parameter_names'];state=cp['state_dict']
        c.equal(len(names),len(set(names)),'unique trainable names');c.require(set(names)<=set(state),'trainable state coverage')
        c.equal(sum(state[name].numel() for name in names),expected_parameters,'same parameter capacity')
        for name,value in state.items():
            c.require(torch.is_tensor(value) and bool(torch.isfinite(value).all()),'finite checkpoint state')
            if name in names:c.equal(value.dtype,torch.float32,'FP32 parameters')
        state_hash=e.tensor_hash(state);frozen=e.tensor_hash({k:v for k,v in state.items() if k not in set(names)})
        c.equal(state_hash,cp['final_hash'],'complete state signature');c.equal(frozen,target['frozen'],'backbone/buffer signature')
        checkpoints.append(dict(checkpoint=item,state_sha256=state_hash,frozen_sha256=frozen))
        del cp,state
    c.equal([r['probe'] for r in raw['initial_access']],[0,1],'only2 source banks')
    for row in raw['initial_access']:
        c.equal(row['numeric_rows_decoded'],list(range(20)),'only source0..19')
        c.equal(row['skipped_rows_numerically_decoded'],[],'no sealed row decoding')
        c.equal(row['used_pickle_or_torch_deserialization'],False,'selective initial reader')
        bank=cfg['initial_banks'][str(row['probe'])]
        c.equal(row['source_path'],bank['path'],'bound source initial path')
        c.equal(row['container_sha256'],bank['sha256'],'bound source initial SHA')
        c.equal(row['global_to_local_index'],{str(i):i for i in range(20)},'original initial namespace')
        c.require(not row['skipped_rows_buffered'],'no sealed row buffered')
        c.equal(set(row['selected_row_sha256']),{str(i) for i in range(20)},'exact selected row digests')
    expected=dict(models=24,checkpoint_sha=24,checkpoint_load=24,weight_checks=48,frozen_checks=48,adapters=24,
        resets=480,episodes=480,archive_writes=480,stabilization_steps=2400,native_steps=actions+2400,
        policy_forward=actions,policy_actions=actions,frozen_encoder=2*actions,spatial_readout=2*actions,
        observations=actions+480,initial_reads=2,numeric_rows=40,hdf5_reads=0,backwards=0,optimizer_updates=0,extra_render_calls=0,sealed_role_reads=0)
    ledger=raw['ledger'];c.equal(ledger['caps'],e.caps(cfg),'frozen caps');c.equal(set(ledger['counts']),set(expected),'all counters')
    for key,want in expected.items():
        counter=ledger['counts'][key]
        c.require(set(counter)=={'attempted','completed'} and all(type(v) is int for v in counter.values()),'typed counters')
        c.equal(counter,dict(attempted=want,completed=want),'actual call count '+key);c.require(want<=ledger['caps'][key],'hard cap '+key)
    c.require(0<=ledger['elapsed_seconds']<=cfg['runtime']['closed_loop_wall_seconds_max'],'wall cap')
    c.equal(raw['denied_payloads'],[],'no bypass attempt');decision=independent_decision(rows);c.equal(raw['decision'],decision,'independent paired gate')
    return dict(status=e.AUDIT_STATUS,checks=c.count,episodes=480,public_frames_checked=frames,
        decision=decision,actual_operations=expected,checkpoint_reads=24,archive_reads=480,checkpoints=checkpoints,
        HDF5_reads=0,initial_bank_reads=0,model_forwards=0,gradients=0,optimizer_updates=0,native_steps=0,
        validation_authorized=False,heldout_authorized=False,qualification_authorized=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    e.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','fresh CPU audit');torch.set_num_threads(1);torch.set_num_interop_threads(1)
    cfg,lineage,_=e.preflight(args.binding);root=Path(cfg['output']);output=root/'eval'
    e.durable_json(root/'audit-started.json',dict(pid=os.getpid(),binding=e.pin(args.binding),no_retry=True))
    try:
        process_path=output/'process.json';process=json.loads(process_path.read_text());claim=json.loads((root/'eval-started.json').read_text())
        e.require(claim==dict(stage='inner_horizon480_eval',binding=e.pin(args.binding),pid=process['pid'],no_automatic_retry=True),'single bound evaluation')
        e.require(process['pid']!=os.getpid() and process['binding']==e.pin(args.binding) and process['config']==e.pin(e.CONFIG)
            and process['lineage']==e.pin(e.LINEAGE) and process['contract']==e.pin(e.CONTRACT) and process['device']=='cuda:0'
            and process['dtype']=='float32' and process['deterministic'] is True and process['matmul_TF32'] is process['cudnn_TF32'] is False
            and process['torch_threads']==process['interop_threads']==1 and process['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
            and process['CPU_thread_environment']=={k:'1' for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']},'bound runtime')
        raw_path=output/'evaluation.json';raw=json.loads(raw_path.read_text())
        journal=[json.loads(s) for s in (output/'episodes.jsonl').read_text().splitlines()];progress=json.loads((output/'progress.json').read_text())
        e.require(journal==raw['rows'] and process['ledger']==raw['ledger'],'durable journal/process ledger')
        e.require(progress['completed_episodes']==480 and progress['pending_episode'] is None and progress['reserved_in_flight_native_steps']==0
            and progress['completed_ledger']['counts']==raw['ledger']['counts'],'completed durable ledger')
        gate=e.PayloadGate(cfg,lineage,audit=True)
        with gate.installed(),zero_update_guard(),torch.no_grad():report=audit_core(cfg,lineage,raw,gate=gate,expected_profile='fixed_inner_horizon_v3')
        e.durable_json(output/'independent-audit.json',dict(**report,raw=e.pin(raw_path),process=e.pin(process_path),
            binding=e.pin(args.binding),pid=os.getpid(),payload_events=gate.events))
        e.durable_json(output/'completion.json',dict(status=e.COMPLETE_STATUS,evaluation=e.pin(raw_path),audit=e.pin(output/'independent-audit.json'),decision=report['decision']))
        print(json.dumps(dict(status=report['status'],checks=report['checks'],decision=report['decision'])),flush=True)
    except BaseException as error:
        e.durable_json(output/'audit-stopped.json',dict(status='audit_rejected_no_retry',error=repr(error)));raise


if __name__=='__main__':main()
