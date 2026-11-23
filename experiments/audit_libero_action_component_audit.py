"""Independent NumPy statistics/gradient geometry; no research model execution.

The analytic check uses an invented two-linear-layer network. Real per-batch
gradients are NOT independently rerun; their saved Gram matrices are audited.
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
from experiments import libero_action_component_audit_execution as e


class Checks:
    def __init__(self):self.count=0
    def yes(self,value,label):
        self.count+=1;e.require(bool(value),'independent audit: '+label)
    def same(self,got,want,label,*,atol=1e-10,rtol=1e-8):
        if isinstance(want,dict):
            self.yes(isinstance(got,dict) and set(got)==set(want),label+' keys')
            for k,v in want.items():self.same(got[k],v,label+'.'+str(k),atol=atol,rtol=rtol)
        elif isinstance(want,list):
            self.yes(isinstance(got,list) and len(got)==len(want),label+' length')
            for i,v in enumerate(want):self.same(got[i],v,label+f'[{i}]',atol=atol,rtol=rtol)
        elif want is None or isinstance(want,(str,bool,int)):
            self.yes(type(got) is type(want) and got==want,label)
        else:self.yes(type(got) in (float,int) and math.isfinite(got) and math.isclose(got,want,abs_tol=atol,rel_tol=rtol),label)


def geometry(gram,size):
    a=np.asarray(gram,np.float64);norm=[math.sqrt(max(0.,float(a[i,i]))) for i in range(3)];den=sum(norm)
    e.require(a.shape==(3,3) and np.isfinite(a).all() and np.allclose(a,a.T,atol=1e-12,rtol=1e-10),'invalid saved Gram')
    e.require(np.linalg.eigvalsh(a)[0]>=-1e-10*max(1.,float(np.trace(a))),'non-PSD saved Gram')
    cos={}
    for i,j in [(0,1),(0,2),(1,2)]:
        cos[e.GROUPS[i]+'__'+e.GROUPS[j]]=None if norm[i]<=1e-12 or norm[j]<=1e-12 else max(-1.,min(1.,float(a[i,j])/(norm[i]*norm[j])))
    return dict(coordinates=size,gram=a.tolist(),norms=dict(zip(e.GROUPS,norm)),rms_gradients={g:norm[i]/math.sqrt(size) for i,g in enumerate(e.GROUPS)},
        norm_shares={g:None if den<=1e-12 else norm[i]/den for i,g in enumerate(e.GROUPS)},cosines=cos,norm_sum=den,
        combined_norm=math.sqrt(max(0.,sum(float(v) for v in a.flat))),translation_dot_total=sum(float(v) for v in a[0]))


def statistics(pred,target):
    p=np.asarray(pred,np.float64);t=np.asarray(target,np.float64);n=len(p);error=np.square(p-t)
    pn=np.sqrt(np.einsum('ij,ij->i',p[:,:3],p[:,:3]));tn=np.sqrt(np.einsum('ij,ij->i',t[:,:3],t[:,:3]))
    eligible=tn>=.01;direction=eligible & (pn>=1e-8);ne=int(eligible.sum());nd=int(direction.sum())
    energy=float(np.square(t[eligible,:3]).sum());all_energy=float(np.square(t[:,:3]).sum())
    ratios=pn[eligible]/tn[eligible]
    cos=np.clip(np.einsum('ij,ij->i',p[direction,:3],t[direction,:3])/(pn[direction]*tn[direction]),-1.,1.)
    translation=dict(rows=n,eligible_rows=ne,eligible_fraction=ne/n,direction_rows=nd,direction_fraction=nd/ne if ne else None,
        target_rms=math.sqrt(all_energy/n),prediction_rms=math.sqrt(float(np.square(p[:,:3]).sum())/n),
        all_rows_rms_ratio=None if all_energy<=1e-24 else math.sqrt(float(np.square(p[:,:3]).sum())/all_energy),
        eligible_rms_ratio=None if not ne or energy<=1e-24 else math.sqrt(float(np.square(p[eligible,:3]).sum())/energy),
        eligible_relative_rmse=None if energy<=1e-24 else math.sqrt(float(error[eligible,:3].sum())/energy),
        ratio_quantiles=None if not ne else np.percentile(ratios,[10,50,90]).tolist(),
        ratio_at_most_half_fraction=None if not ne else int((ratios<=.5).sum())/ne,
        direction_cosine_median=None if not nd else float(np.median(cos)),negative_direction_fraction=None if not nd else int((cos<0).sum())/nd,
        predicted_near_zero_fraction=None if not ne else int((pn[eligible]<1e-8).sum())/ne)
    slices=[(0,3),(3,6),(6,7)]
    return dict(rows=n,axis_mse=(error.sum(0)/n).tolist(),axis_target_mean=(t.sum(0)/n).tolist(),axis_target_std=np.std(t,axis=0).tolist(),
        axis_target_rms=np.sqrt(np.sum(t*t,axis=0)/n).tolist(),original_seven_dimensional_mse=float(error.sum()/(n*7)),
        group_mse={g:float(error[:,lo:hi].sum()/(n*(hi-lo))) for g,(lo,hi) in zip(e.GROUPS,slices)},
        group_original_loss_contribution={g:float(error[:,lo:hi].sum()/(n*7)) for g,(lo,hi) in zip(e.GROUPS,slices)},translation=translation)


def signal(t,blocks):
    quality=t['eligible_rows']>=100 and t['eligible_fraction']>=.1
    shrink=t['eligible_rms_ratio'] is not None and t['eligible_rms_ratio']<=.5
    direction=(t['direction_rows']>=100 and t['direction_fraction'] is not None and t['direction_fraction']>=.5
        and t['direction_cosine_median'] is not None and t['direction_cosine_median']<.5)
    relative=t['eligible_relative_rmse'] is not None and t['eligible_relative_rmse']>=.5
    underfit=quality and relative and (shrink or direction);out={};coverage=quality
    for block,rows in blocks.items():
        shares=[r['norm_shares']['translation'] for r in rows if r['norms']['translation']>1e-12 and r['norm_shares']['translation'] is not None]
        enough=len(shares)>=8 and len(shares)>=.5*len(rows)
        low=enough and sum(v<.1 for v in shares)>=.5*len(shares)
        flags={};covers={}
        for pair in ['translation__rotation','translation__gripper']:
            cos=[r['cosines'][pair] for r in rows if r['cosines'][pair] is not None]
            covers[pair]=len(cos)>=8 and len(cos)>=.5*len(rows)
            flags[pair]=covers[pair] and sum(v<=-.2 for v in cos)>=.5*len(cos)
        conflict=any(flags.values());coverage=coverage and enough
        out[block]=dict(share_coverage_sufficient=enough,low_share=low,conflict=conflict,pair_coverage=covers,pair_conflict=flags,gradient_signal=low or conflict)
    return dict(coverage_sufficient=bool(coverage),translation_underfit_signal=bool(underfit),shrinkage_signal=bool(shrink),direction_signal=bool(direction),
        relative_error_signal=bool(relative),blocks=out,joint_weighting_signal=bool(coverage and underfit and all(v['gradient_signal'] for v in out.values())),
        any_flag=bool(shrink or direction or relative or any(v['gradient_signal'] for v in out.values())))


def decision(per_seed):
    hits=sum(v['joint_weighting_signal'] for v in per_seed.values())
    status='support_designing_one_weighted_candidate' if hits>=2 else ('no_prespecified_anomaly_on_fixed_source_probes'
        if all(v['coverage_sufficient'] and not v['any_flag'] for v in per_seed.values()) else 'mixed_or_insufficient_evidence')
    return dict(status=status,joint_signal_seeds=hits,v7_training_authorized=False,automatic_weight_selection=False,global_causal_exclusion=False,optimizer_updates=0,native_steps=0)


def requested(scopes):
    out={}
    for seed,values in scopes.items():
        hits=[]
        for scope,value in values.items():
            t=value['statistics']['translation'];s=value['signal'];ok=t['eligible_rows']>=100 and t['eligible_fraction']>=.1
            shrink=ok and s['shrinkage_signal'];direction=ok and s['direction_signal'];gradient=any(v['gradient_signal'] for v in s['blocks'].values())
            if shrink or direction or gradient:hits.append(dict(scope=scope,shrinkage=shrink,direction=direction,gradient=gradient))
        out[seed]=hits
    n=sum(bool(v) for v in out.values())
    return dict(triggered=n>=2,signal_seeds=n,per_seed=out,descriptive_only=True,causal_exclusion=False,v7_training_authorized=False)


def check_model(c,arrays,record,checks,metadata):
    ids=[];late=[]
    for i,w in enumerate(metadata['windows']):
        for t in range(w['start'],w['start']+w['valid_length']):ids.append([w['demo'],t,i]);late.append(2*t>=w['demo_action_length'])
    checks.yes(np.array_equal(arrays['row_ids'],ids),'diagnostic exact source row IDs')
    checks.yes(np.array_equal(arrays['late_mask'],late),'diagnostic exact late mask')
    checks.yes(np.abs(arrays['prediction']).max()<=1 and np.abs(arrays['target']).max()<=1,'bounded prediction/target')
    result={}
    for si,scope in enumerate(e.SCOPES):
        mask=np.ones(len(ids),bool) if si==0 else arrays['late_mask'];stats=statistics(arrays['prediction'][mask],arrays['target'][mask]);blocks={};geos={}
        for bi,block in enumerate(e.BLOCKS):
            vectors=arrays[block+'_gradient'][si];gram=np.einsum('ik,jk->ij',vectors,vectors)
            aggregate=geometry(gram,vectors.shape[1]);batches=[geometry(m,vectors.shape[1]) for m in arrays['batch_gram'][si,bi]]
            cancellation={}
            for gi,g in enumerate(e.GROUPS):
                denom=sum(v['norms'][g] for v in batches);ratio=None if denom<=1e-12 else aggregate['norms'][g]/denom
                checks.yes(ratio is None or ratio<=1+1e-8,'batch/aggregate triangle inequality')
                cancellation[g]=None if ratio is None else min(1.,ratio)
            geos[block]=batches;blocks[block]=dict(aggregate=aggregate,batches=batches,cancellation=cancellation)
        s=signal(stats['translation'],geos);value=dict(statistics=stats,blocks=blocks,signal=s)
        checks.same(record['scopes'][scope],value,scope)
        for gi,g in enumerate(e.GROUPS):
            checks.yes(np.isclose(record['scopes']['autograd_loss_contributions'][si][gi],stats['group_original_loss_contribution'][g],atol=1e-7,rtol=1e-6),'autograd loss equals independent7N formula')
        result[scope]=value
    return result


def analytic_self_check(checks):
    """NumPy chain rule versus finite differences, all invented scalars."""
    x=np.array([[.3,-.2],[.1,.7]],np.float64);wr=np.array([[.4,.8],[-.2,.6]])
    wf=np.arange(14,dtype=np.float64).reshape(7,2)/25;target=np.arange(14,dtype=np.float64).reshape(2,7)/19
    for lo,hi in [(0,3),(3,6),(6,7)]:
        z=x@wr.T;pred=z@wf.T;delta=np.zeros_like(pred);delta[:,lo:hi]=2*(pred-target)[:,lo:hi]/14
        analytic=(delta@wf).T@x
        def loss(w):return float(np.square((x@w.T@wf.T-target)[:,lo:hi]).sum()/14)
        for i in range(2):
            for j in range(2):
                plus=wr.copy();minus=wr.copy();plus[i,j]+=1e-6;minus[i,j]-=1e-6
                checks.yes(math.isclose(analytic[i,j],(loss(plus)-loss(minus))/(2e-6),abs_tol=1e-10,rel_tol=1e-7),'invented analytic gradient chain rule')
    return dict(kind='invented_linear_chain_numpy_finite_difference_check',groups=3,coordinates=12,research_gradients_reexecuted=False)


def audit_preparation(c,b,binding):
    destination=Path(c['input_packet']['path']).parent;checks=Checks();result=json.loads((destination/'preparation.json').read_text())
    checks.same(result['science'],e.pin(e.science.CONFIG),'science');checks.same(result['binding'],e.pin(binding),'binding')
    gate=e.PayloadGate();caps=json.loads(e.CONTRACT.read_text())['preparation_audit_caps'];ledger=e.AuditLedger(caps)
    with gate.installed():
        e.hash_admitted(gate,ledger,'packet_hashes',result['packet'])
        arrays=e.load_admitted(gate,ledger,'packet_loads',result['packet'],lambda path:e.read_npz(path,c['input_packet']['members'],bytes_max=c['input_packet']['uncompressed_bytes']))
        metadata=json.loads(Path(c['parents']['window_metadata']['path']).read_text());e.check_packet(c,arrays,metadata)
        actual=ledger.call('feature_hash_checks',e.legacy_feature_hash,arrays)
        checks.yes(actual==result['feature_hash']==c['input_packet']['feature_hash_expected'],'strict historical feature hash')
        for k,v in arrays.items():checks.same(ledger.call('member_hashes',e.array_hash,v),result['member_hashes'][k],'packet member hash')
        for key,cap in e.prep_caps(c).items():
            checks.same(result['ledger']['counts'][key],dict(attempted=cap,completed=cap),'preparation count '+key)
        expected=[]
        for i,w in enumerate(metadata['windows']):
            for member in c['input_preparation']['source_fields']:
                lo=w['start']-(member!='actions');expected.append(dict(window=i,member=member,start=lo,stop=lo+w['valid_length']))
        checks.same(result['slices'],expected,'source slice schedule')
        checks.yes(result['optimizer_updates']==result['native_steps']==result['initial_state_reads']==0,'zero updates/env/initial states')
        access=result['support_access']
        checks.yes(access['task_id']==7 and access['demonstration_role']=='meta_support' and access['demonstration_indices']==list(range(30))
            and access['dataset_path']==c['source']['path'] and access['t0_excluded'] is True and access['simulator_state_access'] is False
            and access['window_count']==432,'source role/causality')
        checks.yes(result['input_bytes']==c['input_packet']['uncompressed_bytes'],'packet byte budget');ledger.exact()
    out=dict(status='passed_independent_source_packet_audit',formal_result=False,science=e.pin(e.science.CONFIG),binding=e.pin(binding),
        preparation=e.pin(destination/'preparation.json'),packet=result['packet'],feature_hash=actual,checks=checks.count,ledger=ledger.snapshot(),payload_events=gate.events,
        source_rereads=0,optimizer_updates=0,native_steps=0)
    e.write_new(destination/'independent-audit.json',out);return dict(status=out['status'],checks=checks.count)


def audit_probe(c,b,binding):
    destination=Path(c['output'])/'probe';checks=Checks();result=json.loads((destination/'result.json').read_text());metadata=json.loads(Path(c['parents']['window_metadata']['path']).read_text())
    checks.same(result['science'],e.pin(e.science.CONFIG),'science');checks.same(result['binding'],e.pin(binding),'binding')
    checks.same(result['packet'],b['packet'],'audited input packet');checks.same([r['seed'] for r in result['models']],c['seeds'],'all fixed seeds')
    caps={k:v for k,v in c['independent_audit_caps'].items() if type(v) is int};ledger=e.AuditLedger(caps);gate=e.PayloadGate();scopes={};total_bytes=total_files=0
    with gate.installed():
        for source,row in zip(c['checkpoints'],result['models']):
            checks.same(row['checkpoint'],source['checkpoint'],'fixed last500 checkpoint')
            checks.yes(row['weight_before']==row['weight_after']==source['checkpoint']['weight_hash'],'unchanged model tensor state')
            ref=row['diagnostic'];e.hash_admitted(gate,ledger,'diagnostic_hashes',ref)
            arrays=e.load_admitted(gate,ledger,'diagnostic_archive_loads',ref,lambda path:e.read_npz(path,e.diagnostic_schema(c),bytes_max=64*1024**2))
            total_bytes+=sum(v.nbytes for v in arrays.values());total_files+=Path(ref['path']).stat().st_size
            scopes[str(row['seed'])]=check_model(c,arrays,row,checks,metadata)
        frozen=decision({seed:r['late_half']['signal'] for seed,r in scopes.items()});broad=requested(scopes)
        checks.same(result['decision'],frozen,'exact frozen decision',atol=0,rtol=0)
        checks.same(result['supplemental_requested_signal'],broad,'exact supplemental decision',atol=0,rtol=0)
        for key,cap in result['ledger']['caps'].items():
            checks.same(cap,c['primary_caps'][key],'primary cap '+key)
            checks.same(result['ledger']['counts'][key],dict(attempted=cap,completed=cap),'primary actual '+key)
        checks.yes(set(result['ledger']['caps'])=={k for k in c['primary_caps'] if not k.endswith('_max')},'complete operation accounting')
        checks.yes(total_bytes==result['diagnostic_bytes']<=c['primary_caps']['diagnostic_uncompressed_bytes_max'],'total diagnostic arrays')
        checks.yes(total_files==result['diagnostic_file_bytes']<=c['primary_caps']['diagnostic_file_bytes_max'],'total diagnostic files')
        checks.yes(result['peak_rss_bytes']<=c['primary_caps']['resident_bytes_max'] and result['ledger']['elapsed_seconds']<=1800,'primary resource budget')
        checks.yes(result['optimizer_updates']==result['native_steps']==result['initial_state_reads']==0,'zero update/env/initial ledger')
        calibration=analytic_self_check(checks);ledger.exact()
    out=dict(status='passed_independent_action_component_audit',formal_result=False,science=e.pin(e.science.CONFIG),binding=e.pin(binding),
        primary=e.pin(destination/'result.json'),checks=checks.count,decision=frozen,supplemental_requested_signal=broad,analytic_calibration=calibration,
        per_seed=scopes,ledger=ledger.snapshot(),payload_events=gate.events,real_forward_or_gradient_reexecuted=False,optimizer_updates=0,native_steps=0)
    e.write_new(destination/'independent-audit.json',out);return dict(status=out['status'],checks=checks.count,decision=frozen,supplemental_requested_signal=broad)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['preparation','probe'],required=True);parser.add_argument('--binding',type=Path,required=True)
    args=parser.parse_args();cfg,b=e.preflight(args.binding,args.stage)
    # Runtime is recorded without importing Torch into the independent engine.
    for k,v in cfg['training_runtime_environment'].items():e.require(__import__('os').environ.get(k)==v,'audit CPU environment differs')
    print(json.dumps(audit_preparation(cfg,b,args.binding) if args.stage=='preparation' else audit_probe(cfg,b,args.binding),allow_nan=False))
