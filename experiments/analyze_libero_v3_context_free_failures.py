"""Public command/state contrasts and exact-pixel keyframe contact sheets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw

from experiments import libero_v3_context_free_failure_review as e
from experiments.analyze_libero_task7_v2_v3_crosscheck import metrics,scalar_metrics
from experiments.audit_libero_flip_replay import independent_summary


def episode_stats(a,scalar=False):
    actions=a['actions'].astype(np.float64);q=a['joint_states'].astype(np.float64);g=a['gripper_states'].astype(np.float64)
    x=actions.tolist();tail=x[-50:];dq=np.diff(q[-51:],axis=0).tolist();lastg=g[-51:].tolist()
    sign=lambda v:(v>0)-(v<0)
    signed=[sign(r[6]) for r in x]
    firstpos=next((i+1 for i,r in enumerate(x) if r[6]>0),None)
    firstneg=next((i+1 for i,r in enumerate(x) if r[6]<0),None)
    after=next((i+1 for i,r in enumerate(x) if firstpos is not None and i+1>firstpos and r[6]<0),None)
    if scalar:
        trans=sum(abs(v) for r in tail for v in r[:3])/(3*len(tail))
        rot=sum(abs(v) for r in tail for v in r[3:6])/(3*len(tail))
        motion=math.sqrt(sum(v*v for r in dq for v in r)/len(dq))
        ranges=[max(r[j] for r in lastg)-min(r[j] for r in lastg) for j in range(2)]
    else:
        trans=float(np.abs(actions[-50:,:3]).mean());rot=float(np.abs(actions[-50:,3:6]).mean())
        motion=float(np.sqrt(np.square(np.diff(q[-51:],axis=0)).sum(axis=1).mean()));ranges=np.ptp(g[-51:],axis=0).tolist()
    return dict(n=len(x),first_positive_gripper_command=firstpos,first_negative_gripper_command=firstneg,
        first_negative_after_positive=after,adjacent_nonzero_sign_flips=sum(signed[i]*signed[i-1]<0 for i in range(1,len(signed))),
        tail50_translation_command_MAE=trans,tail50_rotation_command_MAE=rot,tail50_joint_step_L2_RMS=motion,
        tail50_gripper_qpos_ranges=ranges,terminal_joint_states=q[-1].tolist(),terminal_gripper_states=g[-1].tolist())


def pair_stats(control,candidate,control_success,scalar=False):
    fn=scalar_metrics if scalar else metrics;c,x=control['actions'],candidate['actions'];n=min(len(c),len(x))
    value=fn(c,x,0);value['baseline_success']=control_success
    qc=control['joint_states'][:n+1];qx=candidate['joint_states'][:n+1]
    gc=control['gripper_states'][:n+1];gx=candidate['gripper_states'][:n+1]
    e.require(np.array_equal(qc[0],qx[0]) and np.array_equal(gc[0],gx[0]),'paired public initial states differ')
    if scalar:
        changed=[i for i,(l,r,lg,rg) in enumerate(zip(qc.tolist(),qx.tolist(),gc.tolist(),gx.tolist())) if l!=r or lg!=rg]
        qmax=max(abs(a-b) for l,r in zip(qc.tolist(),qx.tolist()) for a,b in zip(l,r))
        gmax=max(abs(a-b) for l,r in zip(gc.tolist(),gx.tolist()) for a,b in zip(l,r))
    else:
        changed=np.flatnonzero(np.any(qc!=qx,axis=1)|np.any(gc!=gx,axis=1)).tolist()
        qmax=float(np.abs(qc.astype(np.float64)-qx).max());gmax=float(np.abs(gc.astype(np.float64)-gx).max())
    value.update(first_public_joint_or_gripper_difference=changed[0] if changed else None,
        common_prefix_joint_max_abs_delta=float(qmax),common_prefix_gripper_max_abs_delta=float(gmax))
    periods=[]
    for start,stop in e.PERIODS:
        end=min(stop,n)
        if start>end:continue
        m=fn(c[start-1:end],x[start-1:end],0)
        periods.append(dict(start=start,end=end,translation_command_MAE=m['translation_mean_abs_delta'],
            rotation_command_MAE=m['rotation_mean_abs_delta'],gripper_sign_disagreements=m['gripper_sign_disagreements']))
    value['periods']=periods
    if control_success:
        t=len(c);value['at_baseline_native_success']=dict(step=t,baseline_last_action=c[-1].astype(float).tolist(),
            B_action_at_same_step=x[t-1].astype(float).tolist(),baseline_joint_states=control['joint_states'][t].astype(float).tolist(),
            B_joint_states=candidate['joint_states'][t].astype(float).tolist(),baseline_gripper_states=control['gripper_states'][t].astype(float).tolist(),
            B_gripper_states=candidate['gripper_states'][t].astype(float).tolist())
    else:value['at_baseline_native_success']=None
    return value


def reset_check(row,arrays,frames):
    obs={k:frames[k][0] for k in e.CAMERAS};obs.update({k:arrays[k][0] for k in ['joint_states','gripper_states']})
    summary=independent_summary(obs);summary={k:summary[k] for k in ['observation_sha256','component_sha256']}
    e.require(summary==row['source']['reset'],'selected reset disagrees with audited original');return summary


def board(group,all_frames,path):
    times=group['times'];image=Image.new('RGB',(256*len(times),490),'#eeeeee');draw=ImageDraw.Draw(image)
    draw.text((4,4),group['group_id']+' | A / B-prime / C-prime | source public RGB',fill='black')
    draw.text((4,20),'Each tile: agentview LEFT, wrist RIGHT; ended rows show their recorded terminal frame.',fill='black')
    for index,row in enumerate(group['rows']):
        n=row['source']['terminal_step'];values=all_frames[index]
        for column,t in enumerate(times):
            step=min(t,n);x=256*column;y=40+index*150
            label=['A','B-prime','C-prime'][index]+f' g={t} obs={step} final_ok={int(row["source"]["success"])}'
            if t>n:label+=' END'
            draw.text((x+2,y+3),label,fill='black')
            for j,key in enumerate(e.CAMERAS):image.paste(Image.fromarray(values[key][step]),(x+j*128,y+22))
    with Path(path).open('xb') as handle:image.save(handle,format='PNG');handle.flush();os.fsync(handle.fileno())
    e.parent.fsync_directory(Path(path).parent)


def analyze_core(cfg,*,gate,ledger):
    output=Path(cfg['output']);output.mkdir(parents=True,exist_ok=False);e.parent.fsync_directory(output.parent)
    (output/'boards').mkdir();results=[];keyframes=[]
    try:
        with e.zero_compute():
            for group in cfg['groups']:
                loaded=[e.read_row(cfg,row,gate,ledger) for row in group['rows']]
                summaries=[reset_check(r,*data) for r,data in zip(group['rows'],loaded)]
                e.require(summaries[0]==summaries[1]==summaries[2],'three-arm initial public observations differ')
                episodes=[dict(arm=row['source']['arm'],success=row['source']['success'],**episode_stats(data[0])) for row,data in zip(group['rows'],loaded)]
                comparisons={label:pair_stats(loaded[index][0],loaded[1][0],group['rows'][index]['source']['success']) for label,index in [('B_vs_A',0),('B_vs_C',2)]}
                path=output/'boards'/(group['group_id']+'.png');board(group,[data[1] for data in loaded],path)
                results.append(dict(group_id=group['group_id'],probe=group['probe'],seed=group['seed'],initial=group['initial'],
                    episodes=episodes,comparisons=comparisons,board=e.pin(path),times=group['times']))
                for row,data in zip(group['rows'],loaded):
                    keyframes.append(dict(episode_id=row['source']['episode_id'],indices=row['frames'],
                        hashes={key:{str(t):hashlib.sha256(value.tobytes()).hexdigest() for t,value in data[1][key].items()} for key in e.CAMERAS}))
            for key,cap in ledger.caps.items():e.require(ledger.counts[key]==dict(attempted=cap,completed=cap),'exact role budget '+key)
            result=dict(status='complete_readonly28_review_pending_independent_audit',groups=results,keyframes=keyframes,ledger=ledger.snapshot(),
                denied_payloads=gate.denials,no_automatic_retry=True,causes_proven=False,geometry_measured=False,
                interpretation='commands and joint motion are observations, not proof of grasp/contact/relative object position')
            e.durable_json(output/'analysis.json',result);return result
    except BaseException as error:
        e.durable_json(output/'stopped.json',dict(status='stopped_no_retry',error=repr(error),ledger=ledger.snapshot(),completed_groups=len(results)));raise


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    cfg,_=e.preflight(args.binding);gate=e.Gate(cfg);ledger=e.Ledger(cfg['caps_per_process'],seconds=900)
    with gate.installed():result=analyze_core(cfg,gate=gate,ledger=ledger)
    e.durable_json(Path(cfg['output'])/'process.json',dict(pid=os.getpid(),binding=e.pin(args.binding),ledger=result['ledger'],device='CPU',model_forwards=0,native_steps=0))
    print(json.dumps(dict(status=result['status'],groups=len(result['groups']))),flush=True)


if __name__=='__main__':main()
