"""Admission and bounded public members/keyframes for all28 B-prime losses."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import json
from pathlib import Path
import zipfile

import numpy as np

from experiments import libero_v3_context_free_abc_evaluation as parent
from experiments.libero_formal_execution import Ledger

ROOT,require,pin=parent.ROOT,parent.require,parent.pin
ARMS,SEEDS=parent.ARMS,parent.SEEDS
LOG=ROOT/'logs/libero-v3-context-free-failure-review-20261126-v1'
CONFIG=ROOT/'configs/libero-v3-context-free-failure-review_v1.json'
BINDING=ROOT/'configs/libero-v3-context-free-failure-review-binding_v1.json'
CODE=['experiments/libero_v3_context_free_failure_review.py','experiments/analyze_libero_v3_context_free_failures.py',
 'experiments/audit_libero_v3_context_free_failures.py','experiments/execute_libero_v3_context_free_failure_review.py']
TEST='tests/test_libero_v3_context_free_failure_review.py'
DOC='docs/libero-v3-context-free-failure-review-protocol-2026-11-26.md'
NUMERIC=['actions','joint_states','gripper_states','rewards','terminated','truncated']
CAMERAS=['agentview_rgb','eye_in_hand_rgb']
GRID=[0,75,150,225,300]
PERIODS=[(1,50),(51,100),(101,200),(201,300)]
durable_json=parent.durable_json


def selection(rows):
    require(len(rows)==360,'complete audited360 metadata required')
    lookup={(r['probe_task'],r['seed'],r['initial_state_index'],r['arm']):r for r in rows}
    require(len(lookup)==360,'no duplicate identity')
    groups=[]
    for p in [0,1]:
        for s in SEEDS:
            for i in range(20):
                rr=[lookup[(p,s,i,a)] for a in ARMS]
                if not rr[1]['success'] and (rr[0]['success'] or rr[2]['success']):
                    times=sorted(set(GRID+[r['terminal_step'] for r in rr if r['success']]))
                    groups.append(dict(group_id=f'{p}-{s}-{i:02d}',probe=p,seed=s,initial=i,times=times,
                        rows=[dict(source=r,frames=sorted({min(t,r['terminal_step']) for t in times})) for r in rr]))
    return groups


def caps(cfg):
    rows=[r for g in cfg['groups'] for r in g['rows']]
    return dict(archives=len(rows),archive_SHA=len(rows),headers=8*len(rows),numeric_members=6*len(rows),
        numeric_scalars=sum(19*r['source']['terminal_step']+9 for r in rows),
        RGB_selected_frames=sum(2*len(r['frames']) for r in rows),
        RGB_stream_bytes=sum(2*(r['source']['terminal_step']+1)*int(np.prod(cfg['image_shape'])) for r in rows),
        model_constructions=0,model_forwards=0,gradients=0,optimizer_updates=0,native_steps=0,HDF5_reads=0,
        checkpoint_reads=0,initial_bank_reads=0,private_coordinates=0)


def metadata():
    old,_,binding=parent.preflight();root=Path(old['output'])/'eval'
    paths=[root/n for n in ['evaluation.json','independent-audit.json','completion.json','paired-results.csv']]
    raw=json.loads(paths[0].read_text());audit=json.loads(paths[1].read_text());complete=json.loads(paths[2].read_text())
    require(audit['status']==parent.AUDIT_STATUS and complete['status']==parent.COMPLETE_STATUS
        and complete['evaluation']==pin(paths[0]) and complete['audit']==pin(paths[1])
        and audit['raw']==pin(paths[0]) and raw['decision']==audit['decision'],'audited evaluation lineage required')
    ev=json.loads((ROOT/'docs/evidence/libero-v3-context-free-abc-evaluation-results-2026-11-24.json').read_text())
    require(ev['paired_CSV']==pin(paths[3]),'paired table changed')
    with paths[3].open(newline='') as handle:paired=list(csv.DictReader(handle))
    require(len(paired)==120,'full paired CSV required');groups=selection(raw['rows']);require(len(groups)==28,'all28 losses required')
    selected={(g['probe'],g['seed'],g['initial']) for g in groups}
    require(selected=={(int(r['probe_task']),int(r['seed']),int(r['initial_state_index'])) for r in paired
        if r['B_prime_success']=='0' and (r['A_success']=='1' or r['C_prime_success']=='1')},'CSV/JSON selection differs')
    cfg=dict(kind='readonly_context_free_all28_regression_review',version=1,formal_result=False,
        parent_binding=pin(parent.BINDING),metadata=[pin(p) for p in paths],groups=groups,
        image_shape=[128,128,3],grid=GRID,periods=[list(x) for x in PERIODS],members=NUMERIC+CAMERAS,
        source_archive_reuse='read only, all3 arms for every B-fail/baseline-success case',
        selected_outcomes=True,not_population_failure_rate=True,
        frame_rule='grid plus successful-arm endpoints; clamp display at each recorded terminal; no extrapolation',
        output=str(ROOT/'results/libero-v3-context-free-failure-review-20261126-v1'),
        visual_labels=['not_shown_lift','shown_transport_not_near_target','near_target_unfinished','unclear'],
        zero_native_steps=True,no_automatic_retry=True,later_partitions_unlocked=False)
    cfg['caps_per_process']=caps(cfg)
    require(len(groups)*3==84 and cfg['caps_per_process']['numeric_scalars']<=479556
        and cfg['caps_per_process']['RGB_selected_frames']<=1176,'prospective review envelope')
    return cfg,binding


class Gate(parent.base.PayloadGate):
    def __init__(self,cfg):
        super().__init__();self.allowed={str(Path(r['source']['archive']['path']).resolve()) for g in cfg['groups'] for r in g['rows']}
    @contextmanager
    def operation(self,path,kind):
        require(str(Path(path).resolve()) in self.allowed and kind in ['hash','load'],'outside84 read-only archives')
        with super().operation(path,kind):yield


def read_row(cfg,row,gate,ledger):
    source=row['source'];n=source['terminal_step'];item=source['archive'];ledger.begin('archives')
    require(Path(item['path']).stat().st_size<=31_065_536,'compressed container envelope')
    with gate.operation(item['path'],'hash'):require(ledger.call('archive_SHA',pin,item['path'])==item,'source archive SHA changed')
    arrays={};frames={}
    shapes=dict(actions=((n,7),'float32'),joint_states=((n+1,7),'float32'),gripper_states=((n+1,2),'float32'),
        rewards=((n,),'float64'),terminated=((n,),'bool'),truncated=((n,),'bool'))
    shapes.update({k:((n+1,*cfg['image_shape']),'uint8') for k in CAMERAS})
    with gate.operation(item['path'],'load'),zipfile.ZipFile(item['path']) as archive:
        infos=archive.infolist();require(len(infos)==8 and len({r.filename for r in infos})==8
            and {r.filename for r in infos}=={k+'.npy' for k in shapes} and sum(r.file_size for r in infos)<=31_000_000,'exact public member envelope')
        for key,(expected,dt) in shapes.items():
            ledger.begin('headers')
            with archive.open(key+'.npy') as handle:
                magic=np.lib.format.read_magic(handle);require(magic in [(1,0),(2,0)],'NPY header version')
                fn=np.lib.format.read_array_header_1_0 if magic==(1,0) else np.lib.format.read_array_header_2_0
                shape,fortran,dtype=fn(handle)
                require(shape==expected and not fortran and dtype==np.dtype(dt) and not dtype.hasobject,'public shape/dtype before allocation')
                ledger.finish('headers')
                if key in NUMERIC:
                    count=int(np.prod(shape));ledger.begin('numeric_members');ledger.begin('numeric_scalars',count)
                    raw=handle.read(count*dtype.itemsize);require(len(raw)==count*dtype.itemsize and not handle.read(1),'exact numeric payload size')
                    value=np.frombuffer(raw,dtype=dtype).reshape(shape).copy();require(np.isfinite(value).all(),'finite numeric source')
                    value.flags.writeable=False;arrays[key]=value
                    ledger.finish('numeric_members');ledger.finish('numeric_scalars',count)
                else:
                    size=int(np.prod(cfg['image_shape']));wanted=set(row['frames']);selected={}
                    for i in range(n+1):
                        ledger.begin('RGB_stream_bytes',size);raw=handle.read(size);require(len(raw)==size,'truncated RGB stream');ledger.finish('RGB_stream_bytes',size)
                        if i in wanted:
                            ledger.begin('RGB_selected_frames');selected[i]=np.frombuffer(raw,dtype=np.uint8).reshape(cfg['image_shape']).copy();ledger.finish('RGB_selected_frames')
                    require(not handle.read(1) and set(selected)==wanted,'exact selected RGB indices');frames[key]=selected
    require(np.max(np.abs(arrays['actions']))<=1 and not arrays['terminated'][:-1].any() and not arrays['truncated'][:-1].any()
        and bool(arrays['terminated'][-1]) is source['success'] and bool(arrays['truncated'][-1]) is not source['success'],'audited endpoint schema')
    if not source['success']:require(n==300,'full timeout')
    ledger.finish('archives');return arrays,frames


@contextmanager
def zero_compute():
    import torch
    from experiments.libero_action_component_audit_execution import zero_update_guard
    saved=torch.nn.Module.__init__,torch.nn.Module._call_impl
    def deny(*a,**k):raise PermissionError('model construction/forward forbidden in readonly review')
    with zero_update_guard():
        torch.nn.Module.__init__=torch.nn.Module._call_impl=deny
        try:yield
        finally:torch.nn.Module.__init__,torch.nn.Module._call_impl=saved


def preflight(binding=BINDING):
    require(Path(binding).resolve()==BINDING,'fixed readonly binding only')
    cfg,parent_binding=metadata();b=json.loads(Path(binding).read_text())
    require(b['status']=='bound_before_28_review_archive_reads'
        and b['config']==pin(CONFIG) and json.loads(CONFIG.read_text())==cfg,'review binding/scope changed')
    for item in b['code_dependencies']+b['validation']:require(pin(item['path'])==item,'review dependency changed: '+item['path'])
    closure={r['path']:r['sha256'] for r in b['code_dependencies']}
    require({r['path']:r['sha256'] for r in parent_binding['code_dependencies']}.items()<=closure.items(),'parent closure lost')
    for path in [ROOT/n for n in CODE+[TEST,DOC]]+[CONFIG,parent.BINDING]:require(closure.get(str(path))==pin(path)['sha256'],'unbound readonly component')
    require(b['original_payload_reads_before_binding']==b['original_payload_SHA_before_binding']==0,'premature review payload access')
    return cfg,b
