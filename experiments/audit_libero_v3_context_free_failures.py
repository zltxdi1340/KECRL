"""Fresh CPU scalar formula and exact copied-keyframe audit; no model or env."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from experiments import libero_v3_context_free_failure_review as e
from experiments.analyze_libero_v3_context_free_failures import episode_stats,pair_stats,reset_check
from experiments.analyze_libero_task7_v2_v3_crosscheck import crosscheck


def audit_core(cfg,raw,*,gate,ledger):
    e.require(raw['status']=='complete_readonly28_review_pending_independent_audit' and raw['denied_payloads']==[],'complete readonly analysis required')
    e.require([r['group_id'] for r in raw['groups']]==[g['group_id'] for g in cfg['groups']],'exact selected groups')
    checks=0;copied=0;source_reset_count=0;frame_index={r['episode_id']:r for r in raw['keyframes']}
    e.require(len(frame_index)==3*len(cfg['groups']),'all84 keyframe manifests')
    with e.zero_compute():
        for group,result in zip(cfg['groups'],raw['groups']):
            loaded=[e.read_row(cfg,row,gate,ledger) for row in group['rows']]
            summaries=[reset_check(r,*data) for r,data in zip(group['rows'],loaded)]
            e.require(summaries[0]==summaries[1]==summaries[2],'independent reset pairing');source_reset_count+=3
            for row,data,record in zip(group['rows'],loaded,result['episodes']):
                e.require(record['arm']==row['source']['arm'] and record['success']==row['source']['success'],'recorded episode identity')
                expected=dict(arm=record['arm'],success=record['success'],**episode_stats(data[0],scalar=True))
                checks+=crosscheck(record,expected)
                frames=frame_index[row['source']['episode_id']];e.require(frames['indices']==row['frames'],'frozen keyframe selection')
                for key in e.CAMERAS:
                    for t,value in data[1][key].items():
                        e.require(frames['hashes'][key][str(t)]==hashlib.sha256(value.tobytes()).hexdigest(),'selected pixels changed');checks+=1
            for label,index in [('B_vs_A',0),('B_vs_C',2)]:
                expected=pair_stats(loaded[index][0],loaded[1][0],group['rows'][index]['source']['success'],scalar=True)
                checks+=crosscheck(result['comparisons'][label],expected)
            item=result['board'];e.require(Path(item['path']).resolve()==Path(cfg['output'])/'boards'/(group['group_id']+'.png'),'current contact sheet only')
            e.require(e.pin(item['path'])==item,'contact sheet changed')
            with Image.open(item['path']) as image:canvas=np.asarray(image.convert('RGB'))
            e.require(canvas.shape==(490,256*len(group['times']),3),'fixed contact sheet layout')
            for i,row in enumerate(group['rows']):
                for col,t in enumerate(group['times']):
                    for cam,key in enumerate(e.CAMERAS):
                        y=40+i*150+22;x=col*256+cam*128
                        e.require(np.array_equal(canvas[y:y+128,x:x+128],loaded[i][1][key][min(t,row['source']['terminal_step'])]),'contact sheet tile is not exact recorded pixels')
                        copied+=1
        for key,cap in ledger.caps.items():e.require(ledger.counts[key]==dict(attempted=cap,completed=cap),'exact audit budget '+key)
        e.require(raw['ledger']['counts']==ledger.counts and raw['ledger']['caps']==ledger.caps,'independent source read ledger')
    return dict(status='passed_independent_readonly28_scalar_and_keyframe_audit',checks=checks,groups=len(cfg['groups']),
        archives=3*len(cfg['groups']),reset_frames_verified=source_reset_count,contact_sheet_tiles_verified=copied,
        source_read_ledger=ledger.snapshot(),model_forwards=0,native_steps=0,optimizer_updates=0,private_coordinates=0,
        causes_proven=False,geometry_measured=False,later_partitions_unlocked=False)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--binding',type=Path,required=True);args=parser.parse_args()
    e.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU-only audit');cfg,_=e.preflight(args.binding)
    root=Path(cfg['output']);process=json.loads((root/'process.json').read_text());e.require(process['pid']!=os.getpid(),'fresh audit process required')
    raw=json.loads((root/'analysis.json').read_text());gate=e.Gate(cfg);ledger=e.Ledger(cfg['caps_per_process'],seconds=900)
    with gate.installed():result=audit_core(cfg,raw,gate=gate,ledger=ledger)
    e.durable_json(root/'independent-audit.json',dict(**result,pid=os.getpid(),primary_pid=process['pid'],raw=e.pin(root/'analysis.json'),binding=e.pin(args.binding)))
    e.durable_json(root/'completion.json',dict(status='complete_audited_readonly28_review',analysis=e.pin(root/'analysis.json'),audit=e.pin(root/'independent-audit.json')))
    print(json.dumps(dict(status=result['status'],groups=result['groups'],checks=result['checks'])),flush=True)


if __name__=='__main__':main()
